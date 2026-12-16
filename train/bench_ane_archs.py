#!/usr/bin/env python3
"""Phase 1: Export & compile 3 candidate 2-layer ANE screener architectures (FP16 I/O)."""
import os
import subprocess
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import coremltools as ct

COREMLC = "/Applications/Xcode.app/Contents/Developer/Toolchains/XcodeDefault.xctoolchain/usr/bin/coremlcompiler"


class RMSNorm4D(nn.Module):
    def __init__(self, c: int, eps: float = 1e-5):
        super().__init__()
        self.w = nn.Parameter(torch.ones(1, c, 1, 1))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, C, 1, W]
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


class MultiScaleConvBlock(nn.Module):
    """Multi-scale dilated DWConv1D (receptive field +-51/layer) + SwiGLU FFN."""
    def __init__(self, c: int, ff: int):
        super().__init__()
        self.n1 = RMSNorm4D(c)
        self.dw1 = nn.Conv2d(c, c, (1, 7), padding=(0, 3), dilation=(1, 1), groups=c, bias=True)
        self.dw2 = nn.Conv2d(c, c, (1, 7), padding=(0, 12), dilation=(1, 4), groups=c, bias=True)
        self.dw3 = nn.Conv2d(c, c, (1, 7), padding=(0, 36), dilation=(1, 12), groups=c, bias=True)
        self.pw = nn.Conv2d(c, c, 1, bias=True)
        self.n2 = RMSNorm4D(c)
        self.ffn = SwiGLU4D(c, ff)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.n1(x)
        h = self.dw1(h) + self.dw2(h) + self.dw3(h)
        x = x + self.pw(h)
        x = x + self.ffn(self.n2(x))
        return x


class WinAttnBlock(nn.Module):
    """ANE-native 4D Self-Attention over fixed window W + DWConv(k=5) + SwiGLU."""
    def __init__(self, c: int, ff: int, nheads: int = 4):
        super().__init__()
        self.nheads = nheads
        self.hd = c // nheads
        self.scale = self.hd ** -0.5
        self.n1 = RMSNorm4D(c)
        self.dw = nn.Conv2d(c, c, (1, 5), padding=(0, 2), groups=c, bias=True)
        self.wq = nn.Conv2d(c, c, 1, bias=True)
        self.wk = nn.Conv2d(c, c, 1, bias=True)
        self.wv = nn.Conv2d(c, c, 1, bias=True)
        self.wo = nn.Conv2d(c, c, 1, bias=True)
        self.n2 = RMSNorm4D(c)
        self.ffn = SwiGLU4D(c, ff)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, C, 1, W]
        B, C, _, W = x.shape
        h = self.n1(x)
        h = h + self.dw(h)
        q = self.wq(h).reshape(B, self.nheads, self.hd, W)
        k = self.wk(h).reshape(B, self.nheads, self.hd, W)
        v = self.wv(h).reshape(B, self.nheads, self.hd, W)
        # ANE-friendly matmul: [B, H, W, hd] @ [B, H, hd, W] -> [B, H, W, W]
        qt = q.transpose(2, 3)  # [B, H, W, hd]
        scores = torch.matmul(qt, k) * self.scale  # [B, H, W, W]
        probs = F.softmax(scores, dim=-1)
        # [B, H, W, W] @ [B, H, W, hd] -> [B, H, W, hd] -> [B, C, 1, W]
        out = torch.matmul(probs, v.transpose(2, 3)).transpose(2, 3).reshape(B, C, 1, W)
        x = x + self.wo(out)
        x = x + self.ffn(self.n2(x))
        return x


class ScreenerNet(nn.Module):
    def __init__(self, arch: str, c: int, ff: int, nheads: int = 4):
        super().__init__()
        if arch == "conv2l":
            self.b1 = MultiScaleConvBlock(c, ff)
            self.b2 = MultiScaleConvBlock(c, ff)
        elif arch == "attn2l":
            self.b1 = WinAttnBlock(c, ff, nheads)
            self.b2 = WinAttnBlock(c, ff, nheads)
        elif arch == "hybrid2l":
            self.b1 = MultiScaleConvBlock(c, ff)
            self.b2 = WinAttnBlock(c, ff, nheads)
        else:
            raise ValueError(arch)
        self.nf = RMSNorm4D(c)
        self.head = nn.Conv2d(c, 9, 1, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.b1(x)
        x = self.b2(x)
        return self.head(self.nf(x))


def export_one(outdir: str, name: str, arch: str, c: int, ff: int, B: int, W: int):
    torch.manual_seed(0)
    m = ScreenerNet(arch, c, ff, nheads=4).eval()
    nparams = sum(p.numel() for p in m.parameters())
    ex = torch.randn(B, c, 1, W)
    with torch.no_grad():
        traced = torch.jit.trace(m, ex)
    mlm = ct.convert(
        traced,
        inputs=[ct.TensorType(name="x", shape=(B, c, 1, W), dtype=np.float16)],
        outputs=[ct.TensorType(name="logits", dtype=np.float16)],
        convert_to="mlprogram",
        compute_precision=ct.precision.FLOAT16,
        minimum_deployment_target=ct.target.macOS15,
    )
    pkg = os.path.join(outdir, f"{name}.mlpackage")
    mlm.save(pkg)
    subprocess.run([COREMLC, "compile", pkg, outdir], check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    print(f"Exported {name:24s} | params={nparams/1e6:.2f}M ({nparams*2/1e6:.1f} MB fp16) | shape=({B},{c},1,{W})")


def main():
    outdir = "train/checkpoints/ane_arch_bench"
    os.makedirs(outdir, exist_ok=True)
    configs = [
        # C=1 low-latency (B=1, W=256)
        ("conv2l_c192_b1_w256",   "conv2l",   192, 384,  1, 256),
        ("hybrid2l_c192_b1_w256", "hybrid2l", 192, 384,  1, 256),
        ("attn2l_c192_b1_w256",   "attn2l",   192, 384,  1, 256),
        # Batch throughput (B=16, W=256 => 4096 tok/call!)
        ("conv2l_c192_b16_w256",  "conv2l",   192, 384, 16, 256),
        ("hybrid2l_c192_b16_w256","hybrid2l", 192, 384, 16, 256),
        ("attn2l_c192_b16_w256",  "attn2l",   192, 384, 16, 256),
        # Higher capacity C=256, FF=512 (B=16, W=256 => 4096 tok/call!)
        ("conv2l_c256_b16_w256",  "conv2l",   256, 512, 16, 256),
        ("hybrid2l_c256_b16_w256","hybrid2l", 256, 512, 16, 256),
        ("attn2l_c256_b16_w256",  "attn2l",   256, 512, 16, 256),
    ]
    for args in configs:
        export_one(outdir, *args)


if __name__ == "__main__":
    main()
