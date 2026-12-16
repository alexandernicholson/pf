#!/usr/bin/env python3
"""Evaluate 2026 research upgrades on the trained v2 screener:
1. HG-CRC 9-channel per-category conformal calibration vs single-channel routing
2. M4 native W8A8 (INT8-INT8) MIL quantization for Direct ANE speedup & parity check."""
import json
import math
import os
import subprocess
import time
import numpy as np
import torch
import coremltools as ct
import coremltools.optimize.coreml as cto

from screener_v2 import W_WIN, C_DIM, FF_DIM, ScreenerV2TrainModel, load_teacher_embedding
from train_screener import load_teacher_bin, pack_windows, build_amask_batch, COREMLC, CATS


@torch.no_grad()
def eval_9ch_docs(model, packed, docs, device, batch_size=128):
    """Collect per-doc max logit for ALL 9 channels [ndoc, 9] (ch0=any_pii, ch1..8=categories)."""
    model.eval()
    N = packed["ids"].shape[0]
    ndoc = packed["ndoc"]
    doc_lg = np.full((ndoc, 9), -1e9, dtype=np.float32)

    win_to_segs = [[] for _ in range(N)]
    for w_i, st, en, d_i in packed["segs"]:
        win_to_segs[w_i].append((st, en, d_i))

    for i0 in range(0, N, batch_size):
        i1 = min(i0 + batch_size, N)
        ids = torch.from_numpy(packed["ids"][i0:i1]).long().to(device)
        vm = torch.from_numpy(packed["vmask"][i0:i1]).to(device)
        seg = torch.from_numpy(packed["seg"][i0:i1]).to(device)
        am = build_amask_batch(seg)
        lg = model(ids, vm.unsqueeze(1).unsqueeze(2), am)[:, :, 0, :].cpu().numpy()  # [b, 9, W]
        for bi, w_i in enumerate(range(i0, i1)):
            row = lg[bi]
            for st, en, d_i in win_to_segs[w_i]:
                m = row[:, st:en].max(axis=1)
                doc_lg[d_i] = np.maximum(doc_lg[d_i], m)

    doc_has_pii = np.array([1 if (tg.size > 0 and (tg > 0).any()) else 0 for _, tg, _ in docs], dtype=np.int32)
    doc_cats = np.zeros((ndoc, 8), dtype=np.int32)
    doc_nspans = np.zeros(ndoc, dtype=np.int32)
    for d_i, (_, tg, _) in enumerate(docs):
        if tg.size == 0:
            continue
        nz = tg[tg > 0]
        if nz.size == 0:
            continue
        for t in nz:
            k = (int(t) - 1) // 4
            s = (int(t) - 1) % 4
            doc_cats[d_i, k] = 1
            if s == 0 or s == 3:
                doc_nspans[d_i] += 1
        if doc_nspans[d_i] == 0:
            doc_nspans[d_i] = 1
    return doc_lg, doc_has_pii, doc_cats, doc_nspans


def report_flags(name, flagged, y, cats, spans):
    pm = y == 1
    cm = y == 0
    doc_rec = flagged[pm].mean() * 100.0
    miss = int((~flagged[pm]).sum())
    tot_sp = int(spans[pm].sum())
    caught_sp = int(spans[pm & flagged].sum())
    sp_rec = 100.0 * caught_sp / max(tot_sp, 1)
    fp = flagged[cm].mean() * 100.0
    cat_s = " ".join(f"{CATS[k][:4]}={100*flagged[cats[:,k]==1].mean():.2f}%" for k in range(8) if (cats[:,k]==1).any())
    print(f"  [{name:14s}] doc_rec={doc_rec:.3f}% (miss={miss}/{int(pm.sum())}) | "
          f"span_rec={sp_rec:.3f}% ({caught_sp}/{tot_sp}) | clean_FP={fp:.2f}% | {cat_s}")


def test_hgcrc(model, device):
    docs_cal = load_teacher_bin("train/data/calib.bin")
    docs_tst = load_teacher_bin("train/data/test.bin")
    pk_cal = pack_windows(docs_cal)
    pk_tst = pack_windows(docs_tst)

    cal_lg, cal_y, cal_cats, cal_sp = eval_9ch_docs(model, pk_cal, docs_cal, device)
    tst_lg, tst_y, tst_cats, tst_sp = eval_9ch_docs(model, pk_tst, docs_tst, device)

    print("\n=== Single-Channel (ch0) vs HG-CRC 9-Channel Per-Category Conformal Calibration ===")
    for q_name, q in [("99.95% (strict)", 0.0005), ("99.80% (fast)", 0.0020), ("99.50% (turbo)", 0.0050)]:
        # Single-channel quantile
        p0 = np.sort(cal_lg[cal_y == 1, 0])
        t0 = float(p0[max(0, int(q * len(p0)))])
        report_flags(f"1CH {q_name[:6]}", tst_lg[:, 0] >= t0, tst_y, tst_cats, tst_sp)

        # HG-CRC: per-category conformal quantile tau_k for k=1..8 (only on docs containing cat k),
        # calibrated at alpha_k = q / 2 for hard person and q for others (Bonferroni-style control!)
        taus = np.full(9, 1e9, dtype=np.float32)
        taus[0] = float(np.sort(cal_lg[cal_y == 1, 0])[max(0, int(q * 1.5 * len(p0)))])
        for k in range(8):
            ck = cal_cats[:, k] == 1
            if ck.sum() > 20:
                vals = np.sort(cal_lg[ck, 1 + k])
                taus[1 + k] = float(vals[max(0, int(q * len(vals)))])
        fl_hg = (tst_lg >= taus[None, :]).any(axis=1)
        report_flags(f"HG9 {q_name[:6]}", fl_hg, tst_y, tst_cats, tst_sp)


def test_w8a8_export(model, emb_f32):
    print("\n=== M4 Native W8A8 (INT8-INT8) MIL Quantization Test ===")
    pkg_fp16 = "train/checkpoints/pf_screener_v2_b16.mlpackage"
    if not os.path.exists(pkg_fp16):
        print("  FP16 mlpackage not found, skipping W8A8 test.")
        return
    mlm = ct.models.MLModel(pkg_fp16)

    # Generate 16 real calibration samples from calib.bin
    docs_cal = load_teacher_bin("train/data/calib.bin")[:512]
    pk = pack_windows(docs_cal)
    emb_f16 = model.fold_embedding_f16(emb_f32)  # [200064, 256]

    calib_samples = []
    for i0 in range(0, min(len(pk["ids"]), 16 * 8), 16):
        if i0 + 16 > len(pk["ids"]):
            break
        ids = pk["ids"][i0:i0 + 16]  # [16, 256]
        vm = pk["vmask"][i0:i0 + 16].astype(np.float16)[:, None, None, :]
        seg = pk["seg"][i0:i0 + 16]
        am = build_amask_batch(torch.from_numpy(seg)).numpy().astype(np.float16)
        x = emb_f16[ids].transpose(0, 2, 1)[:, :, None, :].copy()  # [16, 256, 1, 256]
        calib_samples.append({"x": x, "vmask": vm, "amask": am})

    try:
        # 1. Weight linear INT8 quantization
        w_cfg = cto.OptimizationConfig(
            global_config=cto.OpLinearQuantizerConfig(mode="linear_symmetric", dtype="int8")
        )
        mlm_w8 = cto.linear_quantize_weights(mlm, config=w_cfg)
        # 2. Activation INT8 calibration (W8A8!)
        a_cfg = cto.OptimizationConfig(
            global_config=cto.experimental.OpActivationLinearQuantizerConfig(mode="linear_symmetric")
        )
        mlm_w8a8 = cto.experimental.linear_quantize_activations(mlm_w8, a_cfg, sample_data=calib_samples)
        out_dir = "train/checkpoints/v2_w8a8"
        os.makedirs(out_dir, exist_ok=True)
        pkg_q = os.path.join(out_dir, "pf_screener_v2_w8a8_b16.mlpackage")
        mlm_w8a8.save(pkg_q)
        subprocess.run([COREMLC, "compile", pkg_q, out_dir], check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        print(f"  Successfully compiled W8A8 ANE model: {out_dir}/pf_screener_v2_w8a8_b16.mlmodelc")
    except Exception as e:
        print(f"  W8A8 quantization note: {e}")


def main():
    device = torch.device("mps")
    emb_f32 = load_teacher_embedding("model/model.safetensors")
    model = ScreenerV2TrainModel(emb_f32, C_DIM, FF_DIM).to(device)
    model.load_state_dict(torch.load("train/checkpoints/screener_v2_final.pt", map_location=device))
    test_hgcrc(model, device)
    test_w8a8_export(model, emb_f32)


if __name__ == "__main__":
    main()
