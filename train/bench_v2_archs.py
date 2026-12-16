#!/usr/bin/env python3
"""Phase 3-v2: Benchmark high-capacity RoPE-enabled 2L/3L ANE screener candidates."""
import math
import os
import subprocess
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import coremltools as ct

COREMLC = "/Applications/Xcode.app/Contents/Developer/Toolchains/XcodeDefault.xctoolchain/usr/bin/coremlcompiler"
W_WIN = 256


class RMSNorm4D(nn.Module):
    def __init__(self, c: int, eps: float = 1e-5):
        super().__init__()
        self.w = nn.Parameter(torch.ones(1, c, 1, 1))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        ms = (x * x).mean(dim=1, keepdim=True)
        return x * torch.rsqrt(ms + self.eps) * self.w


class SwiGLU4D(nn.Module):
    def __init__(self, c: int, ff: int):
        super().__init__()
        self.wg = nn.Conv2d(c, ff, 1, bias=True)
        self.wl = nn.Conv2d(c, ff, 1, bias=True)
        self.wo = nn.Conv2d(ff, c, 1, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.wo(F.silu(self.wg(x)) * self.wl(x))


class LocalConvBlock(nn.Module):
    def __init__(self, c: int, ff: int):
        super().__init__()
        self.n1 = RMSNorm4D(c)
        self.dw1 = nn.Conv2d(c, c, (1, 5), padding=(0, 2), groups=c, bias=True)
        self.dw2 = nn.Conv2d(c, c, (1, 5), padding=(0, 4), dilation=(1, 2), groups=c, bias=True)
        self.pw = nn.Conv2d(c, c, 1, bias=True)
        self.n2 = RMSNorm4D(c)
        self.ffn = SwiGLU4D(c, ff)

    def forward(self, x: torch.Tensor, vmask: torch.Tensor) -> torch.Tensor:
        h = self.n1(x) * vmask
        h = (self.dw1(h) + self.dw2(h)) * vmask
        x = (x + self.pw(h)) * vmask
        x = (x + self.ffn(self.n2(x))) * vmask
        return x


class RoPEAttnBlock(nn.Module):
    """ANE-native RoPE 4-head Window-256 Self-Attention + DWConv(k=3) + SwiGLU.
    Split-half RoPE uses pure elementwise mul/add/sub on baked static cos/sin constants."""
    def __init__(self, c: int, ff: int, nheads: int = 4, w_win: int = W_WIN):
        super().__init__()
        self.c = c
        self.nheads = nheads
        self.hd = c // nheads
        self.half = self.hd // 2
        self.scale = self.hd ** -0.5
        self.w_win = w_win
        self.n1 = RMSNorm4D(c)
        self.dw = nn.Conv2d(c, c, (1, 3), padding=(0, 1), groups=c, bias=True)
        self.wq = nn.Conv2d(c, c, 1, bias=True)
        self.wk = nn.Conv2d(c, c, 1, bias=True)
        self.wv = nn.Conv2d(c, c, 1, bias=True)
        self.wo = nn.Conv2d(c, c, 1, bias=True)
        self.n2 = RMSNorm4D(c)
        self.ffn = SwiGLU4D(c, ff)

        # Static RoPE cos/sin [1, 1, half, W] baked into MIL graph
        pos = torch.arange(w_win, dtype=torch.float32)
        freqs = 1.0 / (10000.0 ** (torch.arange(0, self.hd, 2, dtype=torch.float32) / self.hd))
        ang = torch.outer(freqs, pos)  # [half, W]
        self.register_buffer("rc", ang.cos().unsqueeze(0).unsqueeze(0))  # [1, 1, half, W]
        self.register_buffer("rs", ang.sin().unsqueeze(0).unsqueeze(0))  # [1, 1, half, W]

    def apply_rope(self, t: torch.Tensor) -> torch.Tensor:
        # t: [B, H, hd, W]
        t1 = t[:, :, :self.half, :]
        t2 = t[:, :, self.half:, :]
        y1 = t1 * self.rc - t2 * self.rs
        y2 = t2 * self.rc + t1 * self.rs
        return torch.cat([y1, y2], dim=2)

    def forward(self, x: torch.Tensor, vmask: torch.Tensor, amask: torch.Tensor, B: int) -> torch.Tensor:
        h = self.n1(x) * vmask
        h = (h + self.dw(h)) * vmask
        q = self.apply_rope(self.wq(h).reshape(B, self.nheads, self.hd, self.w_win))
        k = self.apply_rope(self.wk(h).reshape(B, self.nheads, self.hd, self.w_win))
        v = self.wv(h).reshape(B, self.nheads, self.hd, self.w_win)
        scores = torch.matmul(q.transpose(2, 3), k) * self.scale + amask
        probs = F.softmax(scores, dim=-1)
        out = torch.matmul(probs, v.transpose(2, 3)).transpose(2, 3).reshape(B, self.c, 1, self.w_win)
        x = (x + self.wo(out)) * vmask
        x = (x + self.ffn(self.n2(x))) * vmask
        return x


class ScreenerV2Net(nn.Module):
    def __init__(self, arch: str, c: int, ff: int, B: int):
        super().__init__()
        self.B = B
        self.arch = arch
        if arch == "hybrid2l":
            self.l1 = LocalConvBlock(c, ff)
            self.l2 = RoPEAttnBlock(c, ff, 4, W_WIN)
            self.l3 = None
        elif arch == "attn2l":
            self.l1 = RoPEAttnBlock(c, ff, 4, W_WIN)
            self.l2 = RoPEAttnBlock(c, ff, 4, W_WIN)
            self.l3 = None
        elif arch == "hybrid3l":
            self.l1 = LocalConvBlock(c, ff)
            self.l2 = RoPEAttnBlock(c, ff, 4, W_WIN)
            self.l3 = RoPEAttnBlock(c, ff, 4, W_WIN)
        elif arch == "attn3l":
            self.l1 = RoPEAttnBlock(c, ff, 4, W_WIN)
            self.l2 = RoPEAttnBlock(c, ff, 4, W_WIN)
            self.l3 = RoPEAttnBlock(c, ff, 4, W_WIN)
        self.nf = RMSNorm4D(c)
        self.head = nn.Conv2d(c, 9, 1, bias=True)

    def forward(self, x, vmask, amask):
        x = x * vmask
        if self.arch in ("hybrid2l", "hybrid3l"):
            x = self.l1(x, vmask)
        else:
            x = self.l1(x, vmask, amask, self.B)
        x = self.l2(x, vmask, amask, self.B)
        if self.l3 is not None:
            x = self.l3(x, vmask, amask, self.B)
        return self.head(self.nf(x))


def main():
    outdir = "train/checkpoints/v2_arch_bench"
    os.makedirs(outdir, exist_ok=True)
    configs = [
        ("rope_hybrid3l_c192_b16", "hybrid3l", 192, 384, 16),
        ("rope_hybrid2l_c256_b16", "hybrid2l", 256, 512, 16),
        ("rope_attn2l_c256_b16",   "attn2l",   256, 512, 16),
        ("rope_hybrid3l_c256_b16", "hybrid3l", 256, 512, 16),
        ("rope_hybrid3l_c256_b1",  "hybrid3l", 256, 512, 1),
    ]
    for name, arch, c, ff, B in configs:
        m = ScreenerV2Net(arch, c, ff, B).eval()
        np_cnt = sum(p.numel() for p in m.parameters())
        tr = torch.jit.trace(m, (torch.randn(B, c, 1, W_WIN), torch.ones(B, 1, 1, W_WIN), torch.zeros(B, 1, W_WIN, W_WIN)))
        mlm = ct.convert(
            tr,
            inputs=[
                ct.TensorType("x", (B, c, 1, W_WIN), np.float16),
                ct.TensorType("vmask", (B, 1, 1, W_WIN), np.float16),
                ct.TensorType("amask", (B, 1, W_WIN, W_WIN), np.float16),
            ],
            outputs=[ct.TensorType("logits", dtype=np.float16)],
            convert_to="mlprogram",
            compute_precision=ct.precision.FLOAT16,
            minimum_deployment_target=ct.target.macOS15,
        )
        pkg = os.path.join(outdir, f"{name}.mlpackage")
        mlm.save(pkg)
        subprocess.run([COREMLC, "compile", pkg, outdir], check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        print(f"Exported {name:24s} | params={np_cnt/1e6:.2f}M ({np_cnt*2/1e6:.1f} MB fp16)")


if __name__ == "__main__":
    main()
