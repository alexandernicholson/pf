#!/usr/bin/env python3
"""Verify v3 Engram-33 parity across PyTorch FP32, CoreML FP16, and M4 W8A8 on real calib.bin windows."""
import math
import numpy as np
import torch
import coremltools as ct

from screener_v2 import load_teacher_embedding, W_WIN
from screener_v3 import (
    C_DIM, FF_DIM, D_MEM, N_OUT, ENGRAM_SLOTS,
    ScreenerV3TrainModel, build_vocab_tables, compute_engram_hashes_np,
)
from train_screener import load_teacher_bin, pack_windows, build_amask_batch


def main():
    canon_id, ortho_f32, _ = build_vocab_tables("model/o200k_base.tiktoken")
    emb_f32 = load_teacher_embedding("model/model.safetensors")
    model = ScreenerV3TrainModel(emb_f32, ortho_f32, C_DIM, FF_DIM, D_MEM, N_OUT).eval()
    model.load_state_dict(torch.load("train/checkpoints/screener_v3_final.pt", map_location="cpu"))

    # Load exported quantized assets from model/v3 (or model if promoted)
    import os
    prefix = "model/v3" if os.path.exists("model/v3/pf_screener_engram.q8") else "model"
    emb_f16 = np.fromfile(f"{prefix}/pf_screener_emb.f16", dtype=np.float16).reshape(-1, C_DIM)
    can_u32 = np.fromfile(f"{prefix}/pf_screener_canon.u32", dtype=np.uint32)
    assert np.array_equal(can_u32, canon_id), "canon.u32 mismatch!"

    row_dt = np.dtype([("scale", "<f2"), ("q", "i1", (D_MEM,))])
    packed_eng = np.fromfile(f"{prefix}/pf_screener_engram.q8", dtype=row_dt)
    w_eng = packed_eng["q"].astype(np.float32) * packed_eng["scale"].astype(np.float32)[:, None]

    docs_cal = load_teacher_bin("train/data/calib.bin")[:256]
    pk = pack_windows(docs_cal)
    B = 16
    ids_b = pk["ids"][:B]
    seg_b = pk["seg"][:B]
    vm_b = pk["vmask"][:B]
    h_b = compute_engram_hashes_np(ids_b, seg_b, canon_id)
    am_t = build_amask_batch(torch.from_numpy(seg_b))

    with torch.no_grad():
        lg_pt = model(
            torch.from_numpy(ids_b).long(),
            torch.from_numpy(h_b).long(),
            torch.from_numpy(vm_b).unsqueeze(1).unsqueeze(2),
            am_t,
        )[:, :, 0, :].numpy()  # [16, 33, 256]

    x_b = emb_f16[ids_b].transpose(0, 2, 1)[:, :, None, :].copy()
    em_b = (w_eng[h_b].sum(axis=1) * (1.0 / math.sqrt(6.0))).transpose(0, 2, 1)[:, :, None, :]
    em_b = (em_b * vm_b[:, None, None, :]).astype(np.float16)
    inp = {
        "x": x_b,
        "e_mem": em_b,
        "vmask": vm_b.astype(np.float16)[:, None, None, :],
        "amask": am_t.numpy().astype(np.float16),
    }

    for label, pkg in [
        ("CoreML FP16 (b16)", "train/checkpoints/pf_screener_v3_b16.mlpackage"),
        ("CoreML W8A8 (b16)", "train/checkpoints/v3_w8a8/pf_screener_v3_w8a8_b16.mlpackage"),
    ]:
        if not os.path.exists(pkg):
            continue
        mlm = ct.models.MLModel(pkg)
        out = mlm.predict(inp)["logits"][:, :, 0, :].astype(np.float32)
        valid = vm_b > 0.5
        diff = np.abs(lg_pt - out)
        # Mask valid tokens
        vdiff = diff.transpose(0, 2, 1)[valid]
        agree = (lg_pt.argmax(axis=1)[valid] == out.argmax(axis=1)[valid]).mean() * 100.0
        # Compare logit_any
        la_pt = np.log(np.exp(lg_pt[:, 1:, :] - lg_pt[:, 1:, :].max(axis=1, keepdims=True)).sum(axis=1)) + lg_pt[:, 1:, :].max(axis=1) - lg_pt[:, 0, :]
        la_cm = np.log(np.exp(out[:, 1:, :] - out[:, 1:, :].max(axis=1, keepdims=True)).sum(axis=1)) + out[:, 1:, :].max(axis=1) - out[:, 0, :]
        ladiff = np.abs(la_pt[valid] - la_cm[valid])
        print(f"  [{label:18s}] mean_diff={vdiff.mean():.4f} p99_diff={np.percentile(vdiff, 99):.4f} "
              f"logit_any_mean={ladiff.mean():.4f} | 33-class argmax agree={agree:.3f}%")


if __name__ == "__main__":
    main()
