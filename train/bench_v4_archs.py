#!/usr/bin/env python3
"""Benchmark v4 ANE architectures (4L CCAA C=256, 4L CCAA C=192, FP16 vs Conv-Only W8A8)
on real Apple Neural Engine (_ANEClient via bench_direct_ane) and verify CoreML parity."""
import os
import shutil
import subprocess
import time
import numpy as np
import torch
import torch.nn as nn
import coremltools as ct
import coremltools.optimize.coreml as cto
import coremltools.optimize.coreml.experimental as ctoe

from screener_v2 import RMSNorm4D, LocalConvBlock, ALiBiAttnBlock, W_WIN
from screener_v3 import FactorEngramGate, D_MEM

OUT_DIR = "train/checkpoints/v4_arch_bench"
RUNNER = os.environ.get("PF_BENCH_DIRECT_ANE", "train/checkpoints/bench_direct_ane")
COREMLC = "/Applications/Xcode.app/Contents/Developer/Toolchains/XcodeDefault.xctoolchain/usr/bin/coremlcompiler"


class ScreenerV4Core(nn.Module):
    """4-layer CCAA (2 Conv + 2 ALiBi-Attn) + 2 FactorEngramGate + 34-ch (33 BIOES + 1 FoK)."""
    def __init__(self, c: int = 256, ff: int = 512, d_mem: int = D_MEM, n_out: int = 34, nheads: int = 4):
        super().__init__()
        self.c = c
        self.d_mem = d_mem
        self.b0 = LocalConvBlock(c, ff)
        self.g0 = FactorEngramGate(c, d_mem)
        self.b1 = LocalConvBlock(c, ff)
        self.g1 = FactorEngramGate(c, d_mem)
        self.b2 = ALiBiAttnBlock(c, ff, nheads=nheads)
        self.b3 = ALiBiAttnBlock(c, ff, nheads=nheads)
        self.norm = RMSNorm4D(c)
        self.head = nn.Conv2d(c, n_out, 1, bias=True)

    def forward(self, x, e_mem, vmask, amask, B: int):
        h = x * vmask
        h = self.b0(h, vmask)
        h = self.g0(h, e_mem, vmask)
        h = self.b1(h, vmask)
        h = self.g1(h, e_mem, vmask)
        h = self.b2(h, vmask, amask, B)
        h = self.b3(h, vmask, amask, B)
        return self.head(self.norm(h)) * vmask


class ExportWrap(nn.Module):
    def __init__(self, core, B: int):
        super().__init__()
        self.core = core
        self.B = B

    def forward(self, x, e_mem, vmask, amask):
        return self.core(x, e_mem, vmask, amask, self.B)


def compile_and_bench(mlmodel, name: str, B: int):
    pkg = os.path.join(OUT_DIR, f"{name}.mlpackage")
    cdir = os.path.join(OUT_DIR, f"{name}.mlmodelc")
    if os.path.exists(pkg): shutil.rmtree(pkg)
    if os.path.exists(cdir): shutil.rmtree(cdir)
    mlmodel.save(pkg)
    subprocess.run([COREMLC, "compile", pkg, OUT_DIR],
                   check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    p = subprocess.run([RUNNER, cdir, str(B)], capture_output=True, text=True, check=True)
    return p.stdout.strip(), pkg


def test_arch(label: str, c: int, ff: int, nheads: int, try_w8a8: bool = True):
    torch.manual_seed(42)
    core = ScreenerV4Core(c=c, ff=ff, d_mem=D_MEM, n_out=34, nheads=nheads).eval()
    nparams = sum(p.numel() for p in core.parameters())
    print(f"\n=== {label} (params={nparams/1e6:.2f}M) ===")

    for B in [1, 16]:
        wrap = ExportWrap(core, B).eval()
        ex_x = torch.randn(B, c, 1, W_WIN) * 0.5
        ex_e = torch.randn(B, D_MEM, 1, W_WIN) * 0.2
        ex_v = torch.ones(B, 1, 1, W_WIN)
        ex_a = torch.zeros(B, 1, W_WIN, W_WIN)
        with torch.no_grad():
            traced = torch.jit.trace(wrap, (ex_x, ex_e, ex_v, ex_a))
            ref_y = wrap(ex_x, ex_e, ex_v, ex_a).numpy()

        ml = ct.convert(
            traced,
            inputs=[
                ct.TensorType(name="x", shape=(B, c, 1, W_WIN), dtype=np.float16),
                ct.TensorType(name="e_mem", shape=(B, D_MEM, 1, W_WIN), dtype=np.float16),
                ct.TensorType(name="vmask", shape=(B, 1, 1, W_WIN), dtype=np.float16),
                ct.TensorType(name="amask", shape=(B, 1, W_WIN, W_WIN), dtype=np.float16),
            ],
            outputs=[ct.TensorType(name="logits", dtype=np.float16)],
            minimum_deployment_target=ct.target.macOS15,
            compute_precision=ct.precision.FLOAT16,
            compute_units=ct.ComputeUnit.CPU_AND_NE,
        )
        out_fp16, _ = compile_and_bench(ml, f"{label}_fp16_b{B}", B)
        print(f"  [FP16 B={B:2d}] {out_fp16}")

        if try_w8a8 and B == 16:
            # Test safe Conv-only W8A8 quantization (skip vmask/RMSNorm/softmax!)
            try:
                sample_data = []
                for s in range(16):
                    g = torch.Generator().manual_seed(100 + s)
                    sample_data.append({
                        "x": (torch.randn(B, c, 1, W_WIN, generator=g) * 0.5).numpy().astype(np.float16),
                        "e_mem": (torch.randn(B, D_MEM, 1, W_WIN, generator=g) * 0.2).numpy().astype(np.float16),
                        "vmask": np.ones((B, 1, 1, W_WIN), dtype=np.float16),
                        "amask": np.zeros((B, 1, W_WIN, W_WIN), dtype=np.float16),
                    })
                w_cfg = cto.OptimizationConfig(
                    op_type_configs={"conv": cto.OpLinearQuantizerConfig(mode="linear_symmetric", dtype="int8")}
                )
                a_cfg = cto.OptimizationConfig(
                    op_type_configs={"conv": ctoe.OpActivationLinearQuantizerConfig(mode="linear_symmetric")}
                )
                ml_q = cto.linear_quantize_weights(ml, config=w_cfg)
                ml_q = ctoe.linear_quantize_activations(ml_q, config=a_cfg, sample_data=sample_data)
                out_q, _ = compile_and_bench(ml_q, f"{label}_w8a8_b{B}", B)
                # Verify parity via CoreML predict on sample 0
                pred_q = ml_q.predict(sample_data[0])["logits"].astype(np.float32)
                pred_f = ml.predict(sample_data[0])["logits"].astype(np.float32)
                diff = np.abs(pred_q - pred_f).mean()
                agree = (pred_q[:, :33].argmax(axis=1) == pred_f[:, :33].argmax(axis=1)).mean() * 100.0
                print(f"  [W8A8 B={B:2d}] {out_q} | parity mean_diff={diff:.4f}, argmax_agree={agree:.2f}%")
            except Exception as e:
                print(f"  [W8A8 B={B:2d}] FAILED: {e}")


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    test_arch("ccaa_4l_c256", c=256, ff=512, nheads=4, try_w8a8=True)
    test_arch("ccaa_4l_c192", c=192, ff=384, nheads=4, try_w8a8=True)
    shutil.rmtree(OUT_DIR, ignore_errors=True)


if __name__ == "__main__":
    main()
