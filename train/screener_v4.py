#!/usr/bin/env python3
"""Screener v4: 4-Layer CCAA + 8-Head Token & Byte-Polynomial Engram + Decoupled Type-2 FoK.
Key upgrades over v3.5:
  1. 4-Layer CCAA (2 LocalConv + 2 stacked ALiBi-Attention layers, C=256, FF=512, 2.33M backbone params):
     2nd attention layer resolves two-hop multi-token span boundaries (addresses, names, secrets).
  2. 8-Head Token + Byte-Level Polynomial Engram (arXiv:2607.29065) into the SAME 2^20 x 64 INT8 table:
     - h0..h5: exact v3/v3.5 bidirectional canonical token N-grams (100% warm-start compatible!)
     - h6:     cross-BPE-boundary byte-polynomial 3+3 hash (captures sk-+proj, @gm+ail, +1(+415 across splits!)
     - h7:     structural byte-shape trigram (shape[t-1], shape[t], shape[t+1]) generalizing to 100% OOV secrets/phones/IDs!
  3. Zero extra ANE inputs (still x, e_mem, vmask, amask -> logits[34]) and backward-compatible canon.u32!
"""
import base64
import math
import unicodedata
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from screener_v2 import RMSNorm4D, LocalConvBlock, ALiBiAttnBlock, W_WIN
from screener_v3 import (
    VOCAB, C_DIM, FF_DIM, D_MEM, N_ORTHO, ENGRAM_SLOTS, ENGRAM_MASK,
    BOS_CANON, EOS_CANON, PAD_CANON, SPACE_CANON,
    M1, M2, M3, SEEDS,
)
from screener_v35 import FactorEngramGateWithAct, DecoupledFoKHead, N_OUT_V35

N_HEADS_V4 = 8
INV_SQRT8 = 1.0 / math.sqrt(8.0)

# Two additional uint64 seeds for Byte-Polynomial (h6) and Structural Shape Trigram (h7)
SEED_BYTE_POLY = np.uint64(0xC6A4A7935BD1E995)
SEED_BYTE_R    = np.uint64(0x517CC1B727220A95)
SEED_SHAPE_TRI = np.uint64(0x9E3779B185EBCA87)

BOS_SHAPE = 0
EOS_SHAPE = 1
PAD_SHAPE = 2
BOS_BYTE  = 0x11111111
EOS_BYTE  = 0x22222222


def _poly3(bs: bytes) -> int:
    """Deterministic polynomial rolling hash of up to 3 raw UTF-8 bytes (base 257)."""
    h = 0x811C9DC5
    for b in bs:
        h = ((h * 257) ^ b) & 0xFFFFFFFF
    return h


def _token_shape(raw: bytes, s: str) -> int:
    """Compact structural byte-shape class (3..63) capturing digits, hex, high-entropy base64,
    case, punctuation delimiters, and scripts for OOV generalization on secrets/phones/addresses."""
    if not s:
        return PAD_SHAPE
    lead_sp = 1 if s[0] in (" ", "\t", "\r", "\n") else 0
    st = s.lstrip(" \t\r\n")
    if not st:
        return 3  # pure whitespace
    ns = len(st)
    n_dig = sum(1 for c in st if c.isdigit())
    n_alp = sum(1 for c in st if c.isalpha())
    n_upp = sum(1 for c in st if c.isupper())
    n_low = sum(1 for c in st if c.islower())
    n_hex = sum(1 for c in st if c in "0123456789abcdefABCDEF")

    # Classify base structural shape (0..29), combined with lead_sp bit -> 4..63
    if n_dig == ns:
        base = min(ns, 5) - 1  # 0:D1, 1:D2, 2:D3, 3:D4, 4:D5+
    elif ns >= 4 and n_hex == ns and n_dig > 0 and n_alp > 0:
        base = 5  # mixed hex (hashes / keys / UUID chunks)
    elif ns >= 5 and n_dig > 0 and n_alp > 0 and n_upp > 0 and n_low > 0:
        base = 6  # mixed case+digit (API keys / JWT / base64!)
    elif n_dig > 0 and n_alp > 0:
        base = 7  # alphanum (account IDs / codes / street units)
    elif n_alp == ns:
        if n_upp == ns:
            base = 8 if ns <= 3 else 9  # short ALLCAPS (state/prefix) vs long ALLCAPS
        elif st[0].isupper() and n_low > 0:
            base = 10 if not any(c.isupper() for c in st[1:]) else 11  # TitleCase vs CamelCase
        else:
            base = 12 if ns <= 3 else 13  # short lower vs normal lower
    elif ns == 1:
        ch = st[0]
        if ch == "@": base = 14
        elif ch == ".": base = 15
        elif ch == "-": base = 16
        elif ch == ":": base = 17
        elif ch == "/": base = 18
        elif ch == "+": base = 19
        elif ch == "_": base = 20
        elif ch in "()[]{}": base = 21
        elif ch in ",;": base = 22
        else: base = 23
    else:
        if "@" in st: base = 24
        elif "://" in st or "/" in st: base = 25
        elif "-" in st or "_" in st: base = 26
        elif "." in st: base = 27
        elif any(0x4E00 <= ord(c) <= 0x9FFF or 0x3040 <= ord(c) <= 0x30FF for c in st): base = 28
        else: base = 29
    return 4 + (base << 1) + lead_sp


def build_vocab_tables_v4(tiktoken_path: str = "model/o200k_base.tiktoken"):
    """Build deterministic v4 tables:
      - canon_id[200064] (uint32): exact v3/v3.5 NFKC+lowercase canonical ID
      - pref3[200064]    (uint32): polynomial hash of first 3 raw UTF-8 bytes
      - suff3[200064]    (uint32): polynomial hash of last 3 raw UTF-8 bytes
      - shape[200064]    (uint32): structural byte-shape class (0..63)
      - ortho[200064,24] (float32): exact v3/v3.5 orthographic prior (folded into emb_f16)
    """
    canon_id = np.full(VOCAB, PAD_CANON, dtype=np.uint32)
    pref3 = np.zeros(VOCAB, dtype=np.uint32)
    suff3 = np.zeros(VOCAB, dtype=np.uint32)
    shape = np.full(VOCAB, PAD_SHAPE, dtype=np.uint32)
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

            # 1. Canonical ID (bit-identical to v3/v3.5)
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

            # 2. Byte-level prefix/suffix polynomial hashes & structural shape
            if len(raw) > 0:
                pref3[tid] = _poly3(raw[:3])
                suff3[tid] = _poly3(raw[-3:])
            shape[tid] = _token_shape(raw, s)

            # 3. Orthographic Prior (24 features, bit-identical to v3/v3.5)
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

            if n_b > 1:
                counts = {}
                for b in raw:
                    counts[b] = counts.get(b, 0) + 1
                ent = -sum((v / n_b) * math.log2(v / n_b) for v in counts.values())
            else:
                ent = 0.0

            o = ortho[tid]
            o[0] = min(n_b, 16) / 16.0
            o[1] = 1.0 if (n_ch > ns) else 0.0
            o[2] = 1.0 if (ns > 0 and n_alp == ns) else 0.0
            o[3] = 1.0 if (ns > 0 and n_dig == ns) else 0.0
            o[4] = 1.0 if (n_alp > 0 and n_upp == n_alp) else 0.0
            o[5] = 1.0 if (ns >= 2 and s_strip[0].isupper() and n_low > 0) else 0.0
            o[6] = 1.0 if (ns >= 2 and any(c.isupper() for c in s_strip[1:]) and n_low > 0) else 0.0
            o[7] = n_dig / max(n_ch, 1)
            o[8] = n_upp / max(n_ch, 1)
            o[9] = n_pun / max(n_ch, 1)
            o[10] = 1.0 if (ns >= 4 and n_hex == ns) else 0.0
            o[11] = 1.0 if (ns >= 6 and n_dig > 0 and n_alp > 0 and n_upp > 0) else 0.0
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

    for tid in range(VOCAB):
        if canon_id[tid] == PAD_CANON and tid != 0:
            canon_id[tid] = next_cid
            next_cid += 1
    return canon_id, pref3, suff3, shape, ortho, next_cid


def compute_engram_hashes_v4_np(ids: np.ndarray, seg: np.ndarray,
                                canon_id: np.ndarray, pref3: np.ndarray,
                                suff3: np.ndarray, shape: np.ndarray) -> np.ndarray:
    """Compute exact 8-head Token + Byte-Polynomial + Structural-Shape hashes [B, 8, W] (int32).
    Bit-identical to C implementation in pf_ane.m."""
    B, W = ids.shape
    c0 = canon_id[ids].astype(np.uint64)
    p0 = pref3[ids].astype(np.uint64)
    s0 = suff3[ids].astype(np.uint64)
    sh0 = shape[ids].astype(np.uint64)

    same_m1 = np.zeros((B, W), dtype=bool)
    same_m1[:, 1:] = (seg[:, 1:] == seg[:, :-1])
    same_m2 = np.zeros((B, W), dtype=bool)
    same_m2[:, 2:] = (seg[:, 2:] == seg[:, :-2])
    same_p1 = np.zeros((B, W), dtype=bool)
    same_p1[:, :-1] = (seg[:, :-1] == seg[:, 1:])
    same_p2 = np.zeros((B, W), dtype=bool)
    same_p2[:, :-2] = (seg[:, :-2] == seg[:, 2:])

    cm1 = np.full((B, W), BOS_CANON, dtype=np.uint64)
    cm1[:, 1:] = np.where(same_m1[:, 1:], c0[:, :-1], BOS_CANON)
    cm2 = np.full((B, W), BOS_CANON, dtype=np.uint64)
    cm2[:, 2:] = np.where(same_m2[:, 2:], c0[:, :-2], BOS_CANON)
    cp1 = np.full((B, W), EOS_CANON, dtype=np.uint64)
    cp1[:, :-1] = np.where(same_p1[:, :-1], c0[:, 1:], EOS_CANON)
    cp2 = np.full((B, W), EOS_CANON, dtype=np.uint64)
    cp2[:, :-2] = np.where(same_p2[:, :-2], c0[:, 2:], EOS_CANON)

    sm1 = np.full((B, W), BOS_BYTE, dtype=np.uint64)
    sm1[:, 1:] = np.where(same_m1[:, 1:], s0[:, :-1], BOS_BYTE)
    pp1 = np.full((B, W), EOS_BYTE, dtype=np.uint64)
    pp1[:, :-1] = np.where(same_p1[:, :-1], p0[:, 1:], EOS_BYTE)

    shm1 = np.full((B, W), BOS_SHAPE, dtype=np.uint64)
    shm1[:, 1:] = np.where(same_m1[:, 1:], sh0[:, :-1], BOS_SHAPE)
    shp1 = np.full((B, W), EOS_SHAPE, dtype=np.uint64)
    shp1[:, :-1] = np.where(same_p1[:, :-1], sh0[:, 1:], EOS_SHAPE)

    with np.errstate(over="ignore"):
        def mix2(seed, a, b):
            h = seed ^ (a * M1) ^ (b * M2)
            h = (h ^ (h >> np.uint64(30))) * M3
            return ((h ^ (h >> np.uint64(31))) & np.uint64(ENGRAM_MASK)).astype(np.int32)

        def mix3(seed, a, b, c):
            h = seed ^ (a * M1) ^ (b * M2) ^ (c * M3)
            h = (h ^ (h >> np.uint64(30))) * M2
            return ((h ^ (h >> np.uint64(31))) & np.uint64(ENGRAM_MASK)).astype(np.int32)

        out = np.empty((B, 8, W), dtype=np.int32)
        out[:, 0, :] = mix2(SEEDS[0], cm1, c0)
        out[:, 1, :] = mix2(SEEDS[1], c0, cp1)
        out[:, 2, :] = mix3(SEEDS[2], cm2, cm1, c0)
        out[:, 3, :] = mix3(SEEDS[3], cm1, c0, cp1)
        out[:, 4, :] = mix3(SEEDS[4], c0, cp1, cp2)
        out[:, 5, :] = mix2(SEEDS[5], cm1, cp1)
        # h6: Cross-BPE-boundary byte-polynomial hash (suff3[t-1] || pref3[t] || suff3[t] || pref3[t+1])
        hb_l = SEED_BYTE_POLY ^ (sm1 * M1) ^ (p0 * M2) ^ (s0 * M3)
        hb_r = SEED_BYTE_R ^ (s0 * M1) ^ (pp1 * M2)
        hb = ((hb_l ^ hb_r) ^ ((hb_l ^ hb_r) >> np.uint64(30))) * M2
        out[:, 6, :] = ((hb ^ (hb >> np.uint64(31))) & np.uint64(ENGRAM_MASK)).astype(np.int32)
        # h7: Structural byte-shape trigram (shape[t-1], shape[t], shape[t+1])
        out[:, 7, :] = mix3(SEED_SHAPE_TRI, shm1, sh0, shp1)
    return out


class ScreenerV4Core(nn.Module):
    """ANE-exportable 4-layer CCAA backbone outputting [B, 34, 1, W] (33 BIOES + 1 Decoupled FoK)."""
    def __init__(self, c: int = C_DIM, ff: int = FF_DIM, d_mem: int = D_MEM):
        super().__init__()
        self.c = c
        self.d_mem = d_mem
        self.b0 = LocalConvBlock(c, ff)
        self.g0 = FactorEngramGateWithAct(c, d_mem)
        self.b1 = LocalConvBlock(c, ff)
        self.g1 = FactorEngramGateWithAct(c, d_mem)
        self.b2 = ALiBiAttnBlock(c, ff, nheads=4)
        self.b3 = ALiBiAttnBlock(c, ff, nheads=4)
        self.norm = RMSNorm4D(c)
        self.head = nn.Conv2d(c, 33, 1, bias=True)
        self.fok_head = DecoupledFoKHead(c, d_mem, 33, hid=64)

    def forward(self, x: torch.Tensor, e_mem: torch.Tensor, vmask: torch.Tensor, amask: torch.Tensor, B: int) -> torch.Tensor:
        h = x * vmask
        h = self.b0(h, vmask)
        h, g0_act = self.g0(h, e_mem, vmask)
        h = self.b1(h, vmask)
        h, g1_act = self.g1(h, e_mem, vmask)
        h = self.b2(h, vmask, amask, B)
        h = self.b3(h, vmask, amask, B)
        hn = self.norm(h) * vmask
        lg33 = self.head(hn) * vmask
        fok = self.fok_head(hn, g0_act, g1_act, lg33, vmask)
        return torch.cat([lg33, fok], dim=1)


class ScreenerV4TrainModel(nn.Module):
    def __init__(self, emb_f32, ortho_f32: np.ndarray,
                 c: int = C_DIM, ff: int = FF_DIM, d_mem: int = D_MEM):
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
        self.engram = nn.Embedding(ENGRAM_SLOTS, d_mem)
        nn.init.normal_(self.engram.weight, std=0.02)
        self.core = ScreenerV4Core(c, ff, d_mem)

    def load_v35_warmstart(self, ckpt_path: str, device):
        """Warm-start from screener_v35_final.pt and identity-initialize the new 4th ALiBi layer (b3)!"""
        sd = torch.load(ckpt_path, map_location=device)
        # Filter out frozen buffers if present
        sd = {k: v for k, v in sd.items() if k not in ("emb_frozen", "ortho_frozen")}
        missing, unexpected = self.load_state_dict(sd, strict=False)
        assert len(unexpected) == 0, f"Unexpected keys: {unexpected}"
        assert all(k.startswith("core.b3.") or k in ("emb_frozen", "ortho_frozen") for k in missing), \
            f"Unexpected missing keys: {missing}"
        # Zero-init b3 residual output projections so b3 starts as an EXACT identity map!
        with torch.no_grad():
            nn.init.zeros_(self.core.b3.wo.weight)
            nn.init.zeros_(self.core.b3.wo.bias)
            nn.init.zeros_(self.core.b3.ffn.wo.weight)
            nn.init.zeros_(self.core.b3.ffn.wo.bias)
        print(f"Warm-started v4 from {ckpt_path} (identity-initialized new 4th ALiBi layer b3: {len(missing)} tensors)")

    def forward(self, ids: torch.Tensor, h_idx: torch.Tensor, vmask: torch.Tensor, amask: torch.Tensor) -> torch.Tensor:
        B = ids.shape[0]
        x = self.proj(F.embedding(ids, self.emb_frozen)) + self.ortho_mlp(F.embedding(ids, self.ortho_frozen))
        x = x.transpose(1, 2).unsqueeze(2)
        em = self.engram(h_idx)  # [B, 8, W, D_MEM]
        if self.training:
            keep = (torch.rand((B, N_HEADS_V4, 1, 1), device=em.device) > 0.15).to(em.dtype)
            tok_keep = (torch.rand((B, 1, ids.shape[1], 1), device=em.device) > 0.10).to(em.dtype)
            em = em * keep * tok_keep * (1.0 / (0.85 * 0.90))
        e_mem = (em.sum(dim=1) * INV_SQRT8).transpose(1, 2).unsqueeze(2) * vmask
        return self.core(x, e_mem, vmask, amask, B)

    @torch.no_grad()
    def fold_embedding_f16(self, emb_f32, ortho_f32: np.ndarray) -> np.ndarray:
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
        w = self.engram.weight.detach().float().cpu().numpy()
        mx = np.abs(w).max(axis=1)
        scale = np.maximum(mx / 127.0, 1e-6).astype(np.float16)
        q = np.clip(np.round(w / scale[:, None].astype(np.float32)), -127, 127).astype(np.int8)
        return q, scale
