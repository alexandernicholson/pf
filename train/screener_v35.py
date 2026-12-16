#!/usr/bin/env python3
"""Screener v3.5: Warm-Start Engram-33 + Decoupled Type-2 Feeling-of-Knowing (FoK) 34th Channel.
Implements the Two-Decoupled-Channel architecture from 'Feeling of Knowing in LLMs' (2026)
and 'Share the Judge, Learn the Deferral' (Jul 2026):
  - Channels 0..32: Type-1 33-class BIOES logits (warm-started from screener_v3_final.pt)
  - Channel 33:     Type-2 FoK error logit reading [norm(h), g0, g1, lg33] with detached gradients,
                    literally seeing whether FactorEngram gates recognized an entity vs collided/missed!"""
import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from screener_v2 import RMSNorm4D, LocalConvBlock, ALiBiAttnBlock, W_WIN
from screener_v3 import (
    VOCAB, C_DIM, FF_DIM, D_MEM, ENGRAM_SLOTS, INV_SQRT6,
    FactorEngramGate,
)

N_OUT_V35 = 34  # 33 BIOES logits + 1 Decoupled Type-2 FoK error logit


class FactorEngramGateWithAct(FactorEngramGate):
    """Same exact parameters/math as FactorEngramGate, also returning per-basis gate tensor g [B, 64, 1, W]."""
    def forward(self, h: torch.Tensor, e_mem: torch.Tensor, vmask: torch.Tensor):
        q = self.wq(self.nh(h))
        k = self.wk(self.nm(e_mem))
        g = torch.sigmoid(q * k)
        v = self.wv(self.dw(g * e_mem))
        return (h + v) * vmask, g * vmask


class DecoupledFoKHead(nn.Module):
    """Type-2 Metacognitive Feeling-of-Knowing head predicting P(ANE_33 error at token t)."""
    def __init__(self, c: int = C_DIM, d_mem: int = D_MEM, n_cls: int = 33, hid: int = 64):
        super().__init__()
        in_ch = c + d_mem + d_mem + n_cls  # 256 + 64 + 64 + 33 = 417
        self.p1 = nn.Conv2d(in_ch, hid, 1, bias=True)
        self.dw = nn.Conv2d(hid, hid, (1, 3), padding=(0, 1), groups=hid, bias=True)
        self.p2 = nn.Conv2d(hid, 1, 1, bias=True)

    def forward(self, h_norm: torch.Tensor, g0: torch.Tensor, g1: torch.Tensor,
                lg33: torch.Tensor, vmask: torch.Tensor) -> torch.Tensor:
        # Detach during training so Type-2 FoK never perturbs Type-1 BIOES predictions
        z = torch.cat([h_norm.detach(), g0.detach(), g1.detach(), lg33.detach()], dim=1)
        u = F.silu(self.p1(z)) * vmask
        u = F.silu(self.dw(u)) * vmask
        return self.p2(u) * vmask


class ScreenerV35Core(nn.Module):
    """ANE-exportable backbone outputting [B, 34, 1, W] (ch 0..32 = BIOES logits, ch 33 = FoK error logit)."""
    def __init__(self, c: int = C_DIM, ff: int = FF_DIM, d_mem: int = D_MEM):
        super().__init__()
        self.c = c
        self.d_mem = d_mem
        self.b0 = LocalConvBlock(c, ff)
        self.g0 = FactorEngramGateWithAct(c, d_mem)
        self.b1 = LocalConvBlock(c, ff)
        self.g1 = FactorEngramGateWithAct(c, d_mem)
        self.b2 = ALiBiAttnBlock(c, ff, nheads=4)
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
        hn = self.norm(h) * vmask
        lg33 = self.head(hn) * vmask
        fok = self.fok_head(hn, g0_act, g1_act, lg33, vmask)
        return torch.cat([lg33, fok], dim=1)


class ScreenerV35TrainModel(nn.Module):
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
        self.core = ScreenerV35Core(c, ff, d_mem)

    def load_v3_warmstart(self, ckpt_path: str, device):
        """Load 100% of trained v3 Type-1 weights (69.0M params); leaves new DecoupledFoKHead freshly initialized."""
        sd = torch.load(ckpt_path, map_location=device)
        missing, unexpected = self.load_state_dict(sd, strict=False)
        assert len(unexpected) == 0, f"Unexpected keys: {unexpected}"
        assert all(k.startswith("core.fok_head.") for k in missing), f"Unexpected missing keys: {missing}"
        print(f"Warm-started v3.5 from {ckpt_path} (initialized {len(missing)} new FoK tensors)")

    def forward(self, ids: torch.Tensor, h_idx: torch.Tensor, vmask: torch.Tensor, amask: torch.Tensor) -> torch.Tensor:
        B = ids.shape[0]
        x = self.proj(F.embedding(ids, self.emb_frozen)) + self.ortho_mlp(F.embedding(ids, self.ortho_frozen))
        x = x.transpose(1, 2).unsqueeze(2)
        em = self.engram(h_idx)
        if self.training:
            keep = (torch.rand((B, 6, 1, 1), device=em.device) > 0.15).to(em.dtype)
            tok_keep = (torch.rand((B, 1, ids.shape[1], 1), device=em.device) > 0.10).to(em.dtype)
            em = em * keep * tok_keep * (1.0 / (0.85 * 0.90))
        e_mem = (em.sum(dim=1) * INV_SQRT6).transpose(1, 2).unsqueeze(2) * vmask
        return self.core(x, e_mem, vmask, amask, B)

    @torch.no_grad()
    def fold_embedding_f16(self, emb_f32, ortho_f32: np.ndarray) -> np.ndarray:
        self.eval()
        dev = next(self.proj.parameters()).device
        emb_t = emb_f32 if isinstance(emb_f32, torch.Tensor) else torch.from_numpy(emb_f32)
        out = np.empty((emb_t.shape[0], self.core.c), dtype=np.float16)
        for i0 in range(0, emb_t.shape[0], 16384):
            i1 = min(i0 + 16384, emb_t.shape[0])
            y = self.proj(emb_t[i0:i1].float().to(dev)) + self.ortho_mlp(torch.from_numpy(ortho_f32[i0:i1]).to(dev))
            out[i0:i1] = y.cpu().numpy().astype(np.float16)
        return out

    @torch.no_grad()
    def quantize_engram_int8(self):
        w = self.engram.weight.detach().float().cpu().numpy()
        mx = np.abs(w).max(axis=1)
        scale = np.maximum(mx / 127.0, 1e-6).astype(np.float16)
        q = np.clip(np.round(w / scale[:, None].astype(np.float32)), -127, 127).astype(np.int8)
        return q, scale
