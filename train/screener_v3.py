#!/usr/bin/env python3
"""Screener v3: Engram + Chorus + FactorEngram + Folded Byte/Ortho Prior + 33-Class BIOES Conformal Cascade.
- Backbone: 3-layer ALiBi-CCA (C=256, FF=512, 4 heads) + 2 Chorus/FactorEngram basis-level context gates (D_mem=64)
- Output: Full 33-class BIOES logits [B, 33, 1, W] for two-sided Conformal Selective Deferral:
    1. Confident clean window -> skip 1.5B model completely
    2. Confident PII window   -> direct ANE 33-class BIOES Viterbi redaction (zero Metal/SME2!)
    3. Ambiguous window       -> defer +-256-tok slice to 1.5B Metal+SME2 teacher
- Conditional Memory: 6 bidirectional N-gram hash heads (left-2, right-2, left-3, center-3, right-3, skip-2)
  over NFKC+lowercased canonical vocab IDs into a shared 2^20 x 64 table (67.1M params, 35-69 MB quantized mmap).
- Free Byte/Orthographic Prior: 24 deterministic char/script/entropy features folded into emb_f16 at export (0 runtime cost).
"""
import base64
import math
import unicodedata
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from screener_v2 import RMSNorm4D, SwiGLU4D, LocalConvBlock, ALiBiAttnBlock, load_teacher_embedding, W_WIN

VOCAB = 200064
C_DIM = 256
FF_DIM = 512
D_MEM = 64
N_OUT = 33
N_ORTHO = 24
ENGRAM_SLOTS = 1 << 20        # 1,048,576 rows (mask 0xFFFFF -> 0 modulo in C)
ENGRAM_MASK = ENGRAM_SLOTS - 1

BOS_CANON = 0
EOS_CANON = 1
PAD_CANON = 2
SPACE_CANON = 3

# Exact uint64 constants shared bit-for-bit with pf_ane.m
M1 = np.uint64(0x9E3779B97F4A7C15)
M2 = np.uint64(0xBF58476D1CE4E5B9)
M3 = np.uint64(0x94D049BB133111EB)
SEEDS = [
    np.uint64(0x243F6A8885A308D3),  # h0: left bigram (t-1, t)
    np.uint64(0x13198A2E03707344),  # h1: right bigram (t, t+1)
    np.uint64(0xA4093822299F31D0),  # h2: left trigram (t-2, t-1, t)
    np.uint64(0x082EFA98EC4E6C89),  # h3: center trigram (t-1, t, t+1)
    np.uint64(0x452821E638D01377),  # h4: right trigram (t, t+1, t+2)
    np.uint64(0xBE5466CF34E90C6C),  # h5: skip bigram (t-1, t+1)
]
INV_SQRT6 = 1.0 / math.sqrt(6.0)


def build_vocab_tables(tiktoken_path: str = "model/o200k_base.tiktoken"):
    """Build deterministic Tokenizer-Compression canon_id[200064] and orthographic ortho_feat[200064, 24]."""
    canon_id = np.full(VOCAB, PAD_CANON, dtype=np.uint32)
    ortho = np.zeros((VOCAB, N_ORTHO), dtype=np.float32)
    str_to_cid = {}
    next_cid = 4

    with open(tiktoken_path, "r") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            b64, r_str = line.split()
            tid = int(r_str)
            if tid >= VOCAB:
                continue
            raw = base64.b64decode(b64)
            s = raw.decode("utf-8", errors="replace")

            # 1. Engram Tokenizer Compression: NFKC + strip whitespace + lowercase
            norm = unicodedata.normalize("NFKC", s).strip().lower()
            if not norm:
                canon_id[tid] = SPACE_CANON
            else:
                cid = str_to_cid.get(norm)
                if cid is None:
                    cid = next_cid
                    str_to_cid[norm] = cid
                    next_cid += 1
                canon_id[tid] = cid

            # 2. Byte / Character Orthographic Prior (24 features, folded into emb_f16 at export)
            n_ch = len(s)
            n_b = len(raw)
            if n_ch == 0:
                continue
            s_strip = s.lstrip(" \t\r\n")
            ns = len(s_strip)
            n_dig = sum(1 for c in s if c.isdigit())
            n_alp = sum(1 for c in s if c.isalpha())
            n_upp = sum(1 for c in s if c.isupper())
            n_low = sum(1 for c in s if c.islower())
            n_pun = sum(1 for c in s if not c.isalnum() and not c.isspace())
            n_hex = sum(1 for c in s_strip if c in "0123456789abcdefABCDEF")

            has_lat = has_han = has_kana = has_other = 0.0
            for c in s:
                cp = ord(c)
                if 0x41 <= cp <= 0x7A or 0xC0 <= cp <= 0x24F:
                    has_lat = 1.0
                elif 0x4E00 <= cp <= 0x9FFF or 0x3400 <= cp <= 0x4DBF:
                    has_han = 1.0
                elif 0x3040 <= cp <= 0x30FF or 0xFF65 <= cp <= 0xFF9F:
                    has_kana = 1.0
                elif cp >= 0x80:
                    has_other = 1.0

            # Byte Shannon entropy (high for API keys / hashes / base64!)
            if n_b > 1:
                counts = {}
                for b in raw:
                    counts[b] = counts.get(b, 0) + 1
                ent = -sum((v / n_b) * math.log2(v / n_b) for v in counts.values())
            else:
                ent = 0.0

            o = ortho[tid]
            o[0] = min(n_b, 16) / 16.0
            o[1] = 1.0 if (n_ch > ns) else 0.0                                     # leading whitespace
            o[2] = 1.0 if (ns > 0 and n_alp == ns) else 0.0                        # all alpha
            o[3] = 1.0 if (ns > 0 and n_dig == ns) else 0.0                        # all digit
            o[4] = 1.0 if (n_alp > 0 and n_upp == n_alp) else 0.0                  # ALLCAPS
            o[5] = 1.0 if (ns >= 2 and s_strip[0].isupper() and n_low > 0) else 0.0  # TitleCase
            o[6] = 1.0 if (ns >= 2 and any(c.isupper() for c in s_strip[1:]) and n_low > 0) else 0.0  # camel/base64
            o[7] = n_dig / max(n_ch, 1)
            o[8] = n_upp / max(n_ch, 1)
            o[9] = n_pun / max(n_ch, 1)
            o[10] = 1.0 if (ns >= 4 and n_hex == ns) else 0.0                      # hex token
            o[11] = 1.0 if (ns >= 6 and n_dig > 0 and n_alp > 0 and n_upp > 0) else 0.0  # secret/base64-like
            o[12] = 1.0 if "@" in s else 0.0
            o[13] = 1.0 if "." in s else 0.0
            o[14] = 1.0 if "-" in s else 0.0
            o[15] = 1.0 if ":" in s else 0.0
            o[16] = 1.0 if "/" in s else 0.0
            o[17] = 1.0 if "+" in s else 0.0
            o[18] = 1.0 if "_" in s else 0.0
            o[19] = has_lat
            o[20] = has_han
            o[21] = has_kana
            o[22] = has_other
            o[23] = min(ent, 4.0) / 4.0

    # Unique IDs for any remaining special tokens < VOCAB
    for tid in range(VOCAB):
        if canon_id[tid] == PAD_CANON and tid != 0:
            canon_id[tid] = next_cid
            next_cid += 1
    return canon_id, ortho, next_cid


def compute_engram_hashes_np(ids: np.ndarray, seg: np.ndarray, canon_id: np.ndarray) -> np.ndarray:
    """Compute exact 6-head bidirectional N-gram hash indices [B, 6, W] (uint32) with strict doc isolation.
    Bit-identical to C implementation in pf_ane.m."""
    B, W = ids.shape
    c0 = canon_id[ids].astype(np.uint64)

    # Shifted canonical IDs strictly masked by segment ID (doc boundary -> BOS/EOS)
    cm1 = np.full((B, W), BOS_CANON, dtype=np.uint64)
    cm1[:, 1:] = np.where(seg[:, 1:] == seg[:, :-1], c0[:, :-1], BOS_CANON)

    cm2 = np.full((B, W), BOS_CANON, dtype=np.uint64)
    cm2[:, 2:] = np.where(seg[:, 2:] == seg[:, :-2], c0[:, :-2], BOS_CANON)

    cp1 = np.full((B, W), EOS_CANON, dtype=np.uint64)
    cp1[:, :-1] = np.where(seg[:, :-1] == seg[:, 1:], c0[:, 1:], EOS_CANON)

    cp2 = np.full((B, W), EOS_CANON, dtype=np.uint64)
    cp2[:, :-2] = np.where(seg[:, :-2] == seg[:, 2:], c0[:, 2:], EOS_CANON)

    with np.errstate(over="ignore"):
        def mix2(seed, a, b):
            h = seed ^ (a * M1) ^ (b * M2)
            h = (h ^ (h >> np.uint64(30))) * M3
            return ((h ^ (h >> np.uint64(31))) & np.uint64(ENGRAM_MASK)).astype(np.int32)

        def mix3(seed, a, b, c):
            h = seed ^ (a * M1) ^ (b * M2) ^ (c * M3)
            h = (h ^ (h >> np.uint64(30))) * M2
            return ((h ^ (h >> np.uint64(31))) & np.uint64(ENGRAM_MASK)).astype(np.int32)

        out = np.empty((B, 6, W), dtype=np.int32)
        out[:, 0, :] = mix2(SEEDS[0], cm1, c0)
        out[:, 1, :] = mix2(SEEDS[1], c0, cp1)
        out[:, 2, :] = mix3(SEEDS[2], cm2, cm1, c0)
        out[:, 3, :] = mix3(SEEDS[3], cm1, c0, cp1)
        out[:, 4, :] = mix3(SEEDS[4], c0, cp1, cp2)
        out[:, 5, :] = mix2(SEEDS[5], cm1, cp1)
    return out


class FactorEngramGate(nn.Module):
    """FactorEngram (Sep 2026) + Chorus (arXiv:2611.23386) per-basis contextual gating from a shared N-gram table."""
    def __init__(self, c: int, d_mem: int):
        super().__init__()
        self.nh = RMSNorm4D(c)
        self.nm = RMSNorm4D(d_mem)
        self.wq = nn.Conv2d(c, d_mem, 1, bias=False)
        self.wk = nn.Conv2d(d_mem, d_mem, 1, bias=False)
        self.wv = nn.Conv2d(d_mem, c, 1, bias=True)
        self.dw = nn.Conv2d(d_mem, d_mem, (1, 3), padding=(0, 1), groups=d_mem, bias=True)
        # Initialize output projection small so Engram starts near identity and smoothly ramps in
        nn.init.normal_(self.wv.weight, std=0.02)
        nn.init.zeros_(self.wv.bias)

    def forward(self, h: torch.Tensor, e_mem: torch.Tensor, vmask: torch.Tensor) -> torch.Tensor:
        q = self.wq(self.nh(h))
        k = self.wk(self.nm(e_mem))
        g = torch.sigmoid(q * k)
        v = self.wv(self.dw(g * e_mem))
        return (h + v) * vmask


class ScreenerV3Core(nn.Module):
    """Pure ANE-exportable backbone: (x [B,256,1,W], e_mem [B,64,1,W], vmask, amask) -> logits [B,33,1,W]."""
    def __init__(self, c: int = C_DIM, ff: int = FF_DIM, d_mem: int = D_MEM, n_out: int = N_OUT):
        super().__init__()
        self.c = c
        self.d_mem = d_mem
        self.b0 = LocalConvBlock(c, ff)
        self.g0 = FactorEngramGate(c, d_mem)
        self.b1 = LocalConvBlock(c, ff)
        self.g1 = FactorEngramGate(c, d_mem)
        self.b2 = ALiBiAttnBlock(c, ff, nheads=4)
        self.norm = RMSNorm4D(c)
        self.head = nn.Conv2d(c, n_out, 1, bias=True)

    def forward(self, x: torch.Tensor, e_mem: torch.Tensor, vmask: torch.Tensor, amask: torch.Tensor, B: int) -> torch.Tensor:
        h = x * vmask
        h = self.b0(h, vmask)
        h = self.g0(h, e_mem, vmask)
        h = self.b1(h, vmask)
        h = self.g1(h, e_mem, vmask)
        h = self.b2(h, vmask, amask, B)
        return self.head(self.norm(h)) * vmask


class ScreenerV3TrainModel(nn.Module):
    """Training wrapper: frozen 640-d teacher emb -> proj(256) + ortho_mlp(24->256) + Engram table(2^20 x 64) + Core."""
    def __init__(self, emb_f32, ortho_f32: np.ndarray,
                 c: int = C_DIM, ff: int = FF_DIM, d_mem: int = D_MEM, n_out: int = N_OUT):
        super().__init__()
        emb_t = emb_f32 if isinstance(emb_f32, torch.Tensor) else torch.from_numpy(emb_f32)
        self.register_buffer("emb_frozen", emb_t.float())
        self.register_buffer("ortho_frozen", torch.from_numpy(ortho_f32))
        self.proj = nn.Linear(emb_t.shape[1], c, bias=True)
        self.ortho_mlp = nn.Sequential(
            nn.Linear(ortho_f32.shape[1], 128),
            nn.SiLU(),
            nn.Linear(128, c),
        )
        # Shared Chorus/Engram N-gram table: 1,048,576 x 64 = 67.1M conditional memory params
        self.engram = nn.Embedding(ENGRAM_SLOTS, d_mem)
        nn.init.normal_(self.engram.weight, std=0.02)
        self.core = ScreenerV3Core(c, ff, d_mem, n_out)

    def forward(self, ids: torch.Tensor, h_idx: torch.Tensor, vmask: torch.Tensor, amask: torch.Tensor) -> torch.Tensor:
        # ids: [B, W], h_idx: [B, 6, W]
        B = ids.shape[0]
        x = self.proj(F.embedding(ids, self.emb_frozen)) + self.ortho_mlp(F.embedding(ids, self.ortho_frozen))
        x = x.transpose(1, 2).unsqueeze(2)  # [B, C, 1, W]

        # Lookup 6 bidirectional N-gram heads from shared Engram table
        # During training, apply head-level N-gram dropout (p=0.15) to prevent overfitting rare training N-grams!
        em = self.engram(h_idx)  # [B, 6, W, D_MEM]
        if self.training:
            keep = (torch.rand((B, 6, 1, 1), device=em.device) > 0.15).to(em.dtype)
            # Also drop entire e_mem on 10% of tokens so backbone stays rock-solid on OOV N-grams
            tok_keep = (torch.rand((B, 1, ids.shape[1], 1), device=em.device) > 0.10).to(em.dtype)
            em = em * keep * tok_keep * (1.0 / (0.85 * 0.90))
        e_mem = (em.sum(dim=1) * INV_SQRT6).transpose(1, 2).unsqueeze(2) * vmask  # [B, D_MEM, 1, W]
        return self.core(x, e_mem, vmask, amask, B)

    @torch.no_grad()
    def fold_embedding_f16(self, emb_f32, ortho_f32: np.ndarray) -> np.ndarray:
        """Fold proj(emb_640) + ortho_mlp(ortho_24) into [200064, 256] FP16 -> 0 runtime cost for ortho prior!"""
        self.eval()
        dev = next(self.proj.parameters()).device
        emb_t = emb_f32 if isinstance(emb_f32, torch.Tensor) else torch.from_numpy(emb_f32)
        out = np.empty((emb_t.shape[0], self.core.c), dtype=np.float16)
        for i0 in range(0, emb_t.shape[0], 16384):
            i1 = min(i0 + 16384, emb_t.shape[0])
            eb = emb_t[i0:i1].float().to(dev)
            ob = torch.from_numpy(ortho_f32[i0:i1]).to(dev)
            y = self.proj(eb) + self.ortho_mlp(ob)
            out[i0:i1] = y.cpu().numpy().astype(np.float16)
        return out

    @torch.no_grad()
    def quantize_engram_int8(self):
        """Quantize [2^20, 64] Engram table to symmetric per-row INT8 + FP16 scale (69.2 MB total, <0.001 error)."""
        w = self.engram.weight.detach().float().cpu().numpy()  # [M, 64]
        mx = np.abs(w).max(axis=1)
        scale = np.maximum(mx / 127.0, 1e-6).astype(np.float16)
        q = np.clip(np.round(w / scale[:, None].astype(np.float32)), -127, 127).astype(np.int8)
        return q, scale


def logit_any_from_33(logits: torch.Tensor) -> torch.Tensor:
    """Exact log-odds of ANY-PII vs O from 33-class BIOES logits [B, 33, 1, W] -> [B, W]."""
    lg = logits[:, :, 0, :]
    return torch.logsumexp(lg[:, 1:, :], dim=1) - lg[:, 0, :]
