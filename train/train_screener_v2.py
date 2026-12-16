#!/usr/bin/env python3
"""Phase 4-v2: Train 3-layer ALiBi-CCA C=256 ANE Screener on ~40M+ teacher-labeled tokens
with pairwise AUC margin loss + Round-2 hard-example mining + conformal calibration."""
import json
import math
import os
import struct
import subprocess
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import coremltools as ct

from screener_v2 import (
    W_WIN, GAP_TOK, C_DIM, FF_DIM, N_HEADS, N_OUT,
    ScreenerV2TrainModel, load_teacher_embedding,
)
from train_screener import (
    load_teacher_bin, pack_windows, build_amask_batch,
    evaluate_docs, report_operating_point, COREMLC,
)


def compute_loss_v2(logits: torch.Tensor, vmask: torch.Tensor, tags: torch.Tensor, probs: torch.Tensor):
    """Balanced soft-teacher distillation + pairwise AUC margin loss on window max-logits.
    Directly pushes PII window max logits >= +3.5 above clean window max logits without
    biasing clean logits upward."""
    lg = logits.squeeze(2)             # [B, 9, W]
    vm = vmask                         # [B, W]
    p_any = probs[:, :, 0].float().clamp(0.0, 1.0)
    p_cat = probs[:, :, 1:].float().clamp(0.0, 1.0).permute(0, 2, 1)  # [B, 8, W]
    is_span = (tags > 0).float()

    # 1. Exact calibrated token BCE (moderate 4x on true Viterbi spans; clean stays unbiased)
    lg0 = lg[:, 0, :]
    y_tok = torch.where(is_span > 0.5, torch.maximum(p_any, torch.tensor(0.95, device=lg.device)), p_any * 0.35)
    bce0 = F.binary_cross_entropy_with_logits(lg0, y_tok, reduction="none")
    w_tok = 1.0 + 3.0 * is_span
    loss_tok = (bce0 * w_tok * vm).sum() / vm.sum().clamp_min(1.0)

    # 2. Multi-category auxiliary BCE (channels 1..8)
    lgc = lg[:, 1:, :]
    bcec = F.binary_cross_entropy_with_logits(lgc, p_cat, reduction="none")
    wc = 1.0 + 2.0 * (p_cat > 0.25).float()
    loss_cat = (bcec * wc * vm.unsqueeze(1)).sum() / (vm.sum().clamp_min(1.0) * 8.0)

    # 3. Window max-pool BCE (balanced 3x pos / 2x clean with focal penalty on clean FPs)
    lg0_masked = lg0.masked_fill(vm < 0.5, -1e4)
    win_max_lg = lg0_masked.max(dim=1).values
    win_has_pii = ((is_span * vm).max(dim=1).values > 0.5).float()
    win_p = torch.sigmoid(win_max_lg).detach()
    win_bce = F.binary_cross_entropy_with_logits(win_max_lg, win_has_pii, reduction="none")
    win_w = torch.where(win_has_pii > 0.5,
                        torch.full_like(win_p, 3.5),
                        2.0 + 4.0 * (win_p ** 2))
    loss_win = (win_bce * win_w).mean()

    # 4. Pairwise AUC / Margin Ranking Loss between every PII window and every clean window in batch
    pos_scores = win_max_lg[win_has_pii > 0.5]
    neg_scores = win_max_lg[win_has_pii < 0.5]
    if pos_scores.numel() > 0 and neg_scores.numel() > 0:
        # Pairwise diff: [n_pos, n_neg]; want pos - neg >= 3.5
        diff = pos_scores.unsqueeze(1) - neg_scores.unsqueeze(0)
        loss_rank = F.softplus(3.5 - diff).mean()
    else:
        loss_rank = torch.zeros((), device=lg.device)

    return loss_tok + 0.35 * loss_cat + 0.7 * loss_win + 0.35 * loss_rank


def train_epochs_v2(model, packed, device, epochs: int, lr: float, batch_size: int = 64,
                    sample_weights: np.ndarray | None = None, tag: str = "R1"):
    opt = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=lr, weight_decay=1e-2, betas=(0.9, 0.98),
    )
    N = packed["ids"].shape[0]
    indices_base = np.repeat(np.arange(N), sample_weights.astype(np.int32)) if sample_weights is not None else np.arange(N)
    steps_per_epoch = (len(indices_base) + batch_size - 1) // batch_size
    total_steps = epochs * steps_per_epoch
    warmup = max(30, int(0.05 * total_steps))
    step = 0

    for ep in range(1, epochs + 1):
        model.train()
        t0 = time.perf_counter()
        perm = np.random.permutation(indices_base)
        loss_sum = 0.0
        nb = 0
        for i0 in range(0, len(perm), batch_size):
            idx = perm[i0:i0 + batch_size]
            if len(idx) < 4:
                continue
            step += 1
            if step <= warmup:
                cur_lr = lr * step / warmup
            else:
                prog = (step - warmup) / max(1, total_steps - warmup)
                cur_lr = lr * (0.02 + 0.98 * 0.5 * (1.0 + math.cos(math.pi * prog)))
            for pg in opt.param_groups:
                pg["lr"] = cur_lr

            ids = torch.from_numpy(packed["ids"][idx]).long().to(device)
            vm = torch.from_numpy(packed["vmask"][idx]).to(device)
            seg = torch.from_numpy(packed["seg"][idx]).to(device)
            tg = torch.from_numpy(packed["tags"][idx]).long().to(device)
            pr = torch.from_numpy(packed["probs"][idx]).to(device)
            am = build_amask_batch(seg)

            opt.zero_grad(set_to_none=True)
            logits = model(ids, vm.unsqueeze(1).unsqueeze(2), am)
            loss = compute_loss_v2(logits, vm, tg, pr)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

            loss_sum += float(loss.item())
            nb += 1
        dt = time.perf_counter() - t0
        tok_s = (len(perm) * W_WIN) / dt
        print(f"  [{tag} ep {ep}/{epochs}] loss={loss_sum/max(nb,1):.4f} lr={cur_lr:.2e} "
              f"time={dt:.1f}s ({tok_s/1e3:.0f}k tok/s)")


def export_coreml_v2(model: ScreenerV2TrainModel, emb_f32: torch.Tensor, thresholds: dict, out_dir: str = "model"):
    os.makedirs(out_dir, exist_ok=True)
    emb_f16 = model.fold_embedding_f16(emb_f32)
    emb_path = os.path.join(out_dir, "pf_screener_emb.f16")
    emb_f16.tofile(emb_path)
    print(f"Wrote {emb_path} ({emb_f16.shape}, {emb_f16.nbytes/1e6:.1f} MB)")

    backbone = model.backbone.cpu().eval()

    class StaticWrap(nn.Module):
        def __init__(self, bb, B):
            super().__init__()
            self.bb = bb
            self.B = B
        def forward(self, x, vmask, amask):
            return self.bb(x, vmask, amask, static_b=self.B)

    for B in [1, 16]:
        w = StaticWrap(backbone, B).eval()
        ex_x = torch.randn(B, C_DIM, 1, W_WIN)
        ex_vm = torch.ones(B, 1, 1, W_WIN)
        ex_am = torch.zeros(B, 1, W_WIN, W_WIN)
        with torch.no_grad():
            tr = torch.jit.trace(w, (ex_x, ex_vm, ex_am))
        mlm = ct.convert(
            tr,
            inputs=[
                ct.TensorType("x", (B, C_DIM, 1, W_WIN), np.float16),
                ct.TensorType("vmask", (B, 1, 1, W_WIN), np.float16),
                ct.TensorType("amask", (B, 1, W_WIN, W_WIN), np.float16),
            ],
            outputs=[ct.TensorType("logits", dtype=np.float16)],
            convert_to="mlprogram",
            compute_precision=ct.precision.FLOAT16,
            minimum_deployment_target=ct.target.macOS15,
        )
        pkg = f"train/checkpoints/pf_screener_v2_b{B}.mlpackage"
        mlm.save(pkg)
        # Compile to temporary name then atomically swap into model/pf_screener_b{B}.mlmodelc
        tmp_out = "train/checkpoints/v2_compiled"
        os.makedirs(tmp_out, exist_ok=True)
        subprocess.run([COREMLC, "compile", pkg, tmp_out], check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        dst = os.path.join(out_dir, f"pf_screener_b{B}.mlmodelc")
        subprocess.run(["rm", "-rf", dst], check=True)
        subprocess.run(["mv", os.path.join(tmp_out, f"pf_screener_v2_b{B}.mlmodelc"), dst], check=True)
        print(f"Compiled {dst}")

    meta = {
        "version": 2,
        "arch": "alibi_cca_3l",
        "vocab": int(emb_f32.shape[0]),
        "c_dim": C_DIM,
        "ff_dim": FF_DIM,
        "w_win": W_WIN,
        "gap_tok": GAP_TOK,
        "n_out": N_OUT,
        "thresholds_logit": thresholds,
    }
    meta_path = os.path.join(out_dir, "pf_screener.json")
    with open(meta_path, "w") as f:
        json.dump(meta, f, indent=2)
    print(f"Wrote {meta_path}: {meta}")


def main():
    torch.manual_seed(42)
    np.random.seed(42)
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    print(f"Training device: {device}")

    emb_f32 = load_teacher_embedding("model/model.safetensors")
    model = ScreenerV2TrainModel(emb_f32, c=C_DIM, ff=FF_DIM).to(device)
    n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Screener v2 trainable params: {n_train:,} (proj 640->256 + 3L ALiBi-CCA backbone)")

    docs_r1 = load_teacher_bin("train/data/train_r1.bin")
    docs_v2a = load_teacher_bin("train/data/train_v2a.bin")
    docs_v2b = load_teacher_bin("train/data/train_v2b.bin")
    docs_mine = load_teacher_bin("train/data/mine_pool.bin")
    docs_cal = load_teacher_bin("train/data/calib.bin")
    docs_test = load_teacher_bin("train/data/test.bin")

    docs_train = docs_r1 + docs_v2a + docs_v2b
    pk_train = pack_windows(docs_train)
    pk_mine = pack_windows(docs_mine)
    pk_cal = pack_windows(docs_cal)
    pk_test = pack_windows(docs_test)
    print(f"Packed windows: train={len(pk_train['ids']):,}, mine={len(pk_mine['ids']):,}, "
          f"cal={len(pk_cal['ids']):,}, test={len(pk_test['ids']):,}")

    print("\n=== Round 1: Large-Scale Distillation + Pairwise AUC Margin (6 epochs) ===")
    train_epochs_v2(model, pk_train, device, epochs=6, lr=2.2e-3, batch_size=96, tag="V2-R1")
    cal_lg, _, cal_y, cal_cats, cal_sp = evaluate_docs(model, pk_cal, docs_cal, device)
    print("Round 1 calib sweep:")
    for thr in [-4.0, -3.0, -2.0, -1.0, -0.5, 0.0, 0.5]:
        report_operating_point(f"R1@{thr:+.1f}", thr, cal_lg, cal_y, cal_cats, cal_sp)

    print("\n=== Round 2: Hard-Example Mining on Unseen mine_pool (3 epochs) ===")
    m_lg, m_pr, m_y, _, _ = evaluate_docs(model, pk_mine, docs_mine, device)
    hard_fn_docs = set(np.where((m_y == 1) & (m_pr < 0.35))[0].tolist())
    hard_fp_docs = set(np.where((m_y == 0) & (m_pr > 0.02))[0].tolist())
    print(f"Mined from {len(docs_mine)} unseen docs: {len(hard_fn_docs)} hard PII docs, "
          f"{len(hard_fp_docs)} hard clean FP docs")

    docs_r2 = docs_train + docs_mine
    pk_r2 = pack_windows(docs_r2)
    off_d = len(docs_train)
    win_w = np.ones(len(pk_r2["ids"]), dtype=np.int32)
    for w_i, _, _, d_i in pk_r2["segs"]:
        if d_i >= off_d:
            md = d_i - off_d
            if md in hard_fn_docs:
                win_w[w_i] = max(win_w[w_i], 8)
            elif md in hard_fp_docs:
                win_w[w_i] = max(win_w[w_i], 6)
    print(f"Round 2 effective windows: {int(win_w.sum()):,} (base {len(win_w):,})")
    train_epochs_v2(model, pk_r2, device, epochs=3, lr=5.0e-4, batch_size=96, sample_weights=win_w, tag="V2-R2")

    os.makedirs("train/checkpoints", exist_ok=True)
    torch.save(model.state_dict(), "train/checkpoints/screener_v2_final.pt")

    print("\n=== Conformal Calibration on Strictly Held-Out calib.bin ===")
    cal_lg, _, cal_y, cal_cats, cal_sp = evaluate_docs(model, pk_cal, docs_cal, device)
    pii_logits_cal = np.sort(cal_lg[cal_y == 1])
    n_pii_cal = len(pii_logits_cal)
    q0005 = float(pii_logits_cal[max(0, int(0.0005 * n_pii_cal))])
    q0020 = float(pii_logits_cal[max(0, int(0.0020 * n_pii_cal))])
    q0050 = float(pii_logits_cal[max(0, int(0.0050 * n_pii_cal))])
    thresholds = {
        "ultra":  round(q0005 - 0.5, 4),
        "strict": round(q0020, 4),
        "fast":   round(q0050, 4),
    }
    print(f"Calibrated thresholds (n_pii_cal={n_pii_cal}): {thresholds}")
    for mode, thr in thresholds.items():
        report_operating_point(f"CAL:{mode}", thr, cal_lg, cal_y, cal_cats, cal_sp)

    print("\n=== Final Unseen Test Evaluation (test.bin — identical split to v1!) ===")
    test_lg, _, test_y, test_cats, test_sp = evaluate_docs(model, pk_test, docs_test, device)
    for mode, thr in thresholds.items():
        report_operating_point(f"TST:{mode}", thr, test_lg, test_y, test_cats, test_sp)
    print("Detailed test sweep:")
    for thr in [-4.0, -3.5, -3.0, -2.5, -2.0, -1.5, -1.0, -0.5, 0.0]:
        report_operating_point(f"T@{thr:+.1f}", thr, test_lg, test_y, test_cats, test_sp)

    print("\n=== Exporting v2 CoreML FP16 ANE Models + Folded [200064, 256] Embedding Table ===")
    export_coreml_v2(model, emb_f32, thresholds, out_dir="model")


if __name__ == "__main__":
    main()
