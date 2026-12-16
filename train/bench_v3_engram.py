#!/usr/bin/env python3
"""Benchmark v3 Engram + Chorus + FactorEngram 33-Class BIOES ANE architectures directly on _ANEClient (FP16 & W8A8)."""
import os
import subprocess
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import coremltools as ct
import coremltools.optimize.coreml as cto

from screener_v2 import RMSNorm4D, SwiGLU4D, LocalConvBlock, ALiBiAttnBlock, W_WIN

COREMLC = "/Applications/Xcode.app/Contents/Developer/Toolchains/XcodeDefault.xctoolchain/usr/bin/coremlcompiler"
OUT_DIR = "train/checkpoints/v3_arch_bench"
BENCH_BIN = os.environ.get("PF_BENCH_DIRECT_ANE", "train/checkpoints/bench_direct_ane")


class EngramScalarGate(nn.Module):
    """DeepSeek Engram (arXiv:2601.07372) scalar context-gated conditional memory injection."""
    def __init__(self, c: int, d_mem: int):
        super().__init__()
        self.nh = RMSNorm4D(c)
        self.nm = RMSNorm4D(d_mem)
        self.wk = nn.Conv2d(d_mem, c, 1, bias=False)
        self.wv = nn.Conv2d(d_mem, c, 1, bias=False)
        self.dw = nn.Conv2d(c, c, (1, 3), padding=(0, 1), groups=c, bias=True)
        self.scale = c ** -0.5

    def forward(self, h: torch.Tensor, e_mem: torch.Tensor, vmask: torch.Tensor) -> torch.Tensor:
        q = self.nh(h)
        k = self.wk(self.nm(e_mem))
        alpha = torch.sigmoid((q * k).sum(dim=1, keepdim=True) * self.scale)
        v = self.wv(e_mem) * alpha
        return (h + self.dw(v)) * vmask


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

    def forward(self, h: torch.Tensor, e_mem: torch.Tensor, vmask: torch.Tensor) -> torch.Tensor:
        q = self.wq(self.nh(h))
        k = self.wk(self.nm(e_mem))
        g = torch.sigmoid(q * k)
        v = self.wv(self.dw(g * e_mem))
        return (h + v) * vmask


class Engram33Backbone(nn.Module):
    def __init__(self, c: int, ff: int, d_mem: int, gate_type: str = "factor",
                 layers: str = "CCA", nheads: int = 4, n_out: int = 33):
        super().__init__()
        self.c = c
        self.d_mem = d_mem
        self.layer_types = layers
        self.blocks = nn.ModuleList()
        self.gates = nn.ModuleList()
        for idx, lt in enumerate(layers):
            if lt == "C":
                self.blocks.append(LocalConvBlock(c, ff))
            else:
                self.blocks.append(ALiBiAttnBlock(c, ff, nheads=nheads))
            # Chorus-style shared memory read in early layers (before attention!)
            if idx < len(layers) - 1:
                self.gates.append(
                    FactorEngramGate(c, d_mem) if gate_type == "factor" else EngramScalarGate(c, d_mem)
                )
            else:
                self.gates.append(nn.Identity())
        self.norm = RMSNorm4D(c)
        self.head = nn.Conv2d(c, n_out, 1, bias=True)

    def forward(self, x: torch.Tensor, e_mem: torch.Tensor, vmask: torch.Tensor, amask: torch.Tensor, B: int) -> torch.Tensor:
        h = x * vmask
        for idx, (blk, lt) in enumerate(zip(self.blocks, self.layer_types)):
            h = blk(h, vmask) if lt == "C" else blk(h, vmask, amask, B)
            if idx < len(self.blocks) - 1:
                h = self.gates[idx](h, e_mem, vmask)
        return self.head(self.norm(h)) * vmask


class StaticWrap(nn.Module):
    def __init__(self, net: nn.Module, B: int):
        super().__init__()
        self.net = net
        self.B = B

    def forward(self, x, e_mem, vmask, amask):
        return self.net(x, e_mem, vmask, amask, self.B)


def export_and_bench(name: str, net: nn.Module, B: int = 16, do_w8a8: bool = True):
    net.eval()
    nparams = sum(p.numel() for p in net.parameters())
    os.makedirs(OUT_DIR, exist_ok=True)
    wrap = StaticWrap(net, B).eval()
    x = torch.randn(B, net.c, 1, W_WIN)
    em = torch.randn(B, net.d_mem, 1, W_WIN)
    vm = torch.ones(B, 1, 1, W_WIN)
    am = torch.zeros(B, 1, W_WIN, W_WIN)
    with torch.no_grad():
        tr = torch.jit.trace(wrap, (x, em, vm, am))
    mlm = ct.convert(
        tr,
        convert_to="mlprogram",
        compute_precision=ct.precision.FLOAT16,
        minimum_deployment_target=ct.target.macOS15,
        inputs=[
            ct.TensorType(name="x", shape=(B, net.c, 1, W_WIN), dtype=np.float16),
            ct.TensorType(name="e_mem", shape=(B, net.d_mem, 1, W_WIN), dtype=np.float16),
            ct.TensorType(name="vmask", shape=(B, 1, 1, W_WIN), dtype=np.float16),
            ct.TensorType(name="amask", shape=(B, 1, W_WIN, W_WIN), dtype=np.float16),
        ],
        outputs=[ct.TensorType(name="logits", dtype=np.float16)],
    )
    pkg = os.path.join(OUT_DIR, f"{name}_b{B}.mlpackage")
    mlm.save(pkg)
    subprocess.run([COREMLC, "compile", pkg, OUT_DIR], check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    mc = os.path.join(OUT_DIR, f"{name}_b{B}.mlmodelc")
    print(f"\n>>> {name} (params={nparams:,}, C={net.c}, D_mem={net.d_mem}, B={B})")
    subprocess.run([BENCH_BIN, mc, str(B)], check=True)

    if do_w8a8 and B == 16:
        w_cfg = cto.OptimizationConfig(global_config=cto.OpLinearQuantizerConfig(mode="linear_symmetric", dtype="int8"))
        mlm_w8 = cto.linear_quantize_weights(mlm, config=w_cfg)
        a_cfg = cto.OptimizationConfig(global_config=cto.experimental.OpActivationLinearQuantizerConfig(mode="linear_symmetric"))
        samples = [{
            "x": np.random.randn(B, net.c, 1, W_WIN).astype(np.float16),
            "e_mem": np.random.randn(B, net.d_mem, 1, W_WIN).astype(np.float16),
            "vmask": np.ones((B, 1, 1, W_WIN), dtype=np.float16),
            "amask": np.zeros((B, 1, W_WIN, W_WIN), dtype=np.float16),
        } for _ in range(4)]
        mlm_q = cto.experimental.linear_quantize_activations(mlm_w8, a_cfg, sample_data=samples)
        pkg_q = os.path.join(OUT_DIR, f"{name}_w8a8_b{B}.mlpackage")
        mlm_q.save(pkg_q)
        subprocess.run([COREMLC, "compile", pkg_q, OUT_DIR], check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        mc_q = os.path.join(OUT_DIR, f"{name}_w8a8_b{B}.mlmodelc")
        print(f">>> {name} [W8A8]")
        subprocess.run([BENCH_BIN, mc_q, str(B)], check=True)


def main():
    candidates = [
        ("v3_factor_cca_c256_m64",  Engram33Backbone(256, 512, 64,  "factor", "CCA",  4, 33)),
        ("v3_scalar_cca_c256_m64",  Engram33Backbone(256, 512, 64,  "scalar", "CCA",  4, 33)),
        ("v3_factor_cca_c256_m128", Engram33Backbone(256, 512, 128, "factor", "CCA",  4, 33)),
        ("v3_factor_ccaa_c192_m64", Engram33Backbone(192, 384, 64,  "factor", "CCAA", 4, 33)),
        ("v3_factor_ccaa_c256_m64", Engram33Backbone(256, 512, 64,  "factor", "CCAA", 4, 33)),
    ]
    for name, net in candidates:
        export_and_bench(name, net, B=16, do_w8a8=True)


if __name__ == "__main__":
    main()
