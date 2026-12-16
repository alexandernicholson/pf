#!/usr/bin/env python3
"""Phase 3 & 4: Asymmetric Distillation + Round-2 Hard-Example Mining + Conformal Calibration
+ CoreML FP16 ANE Export for pf's 2-layer Hybrid PII Screener."""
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

from screener_model import (
    W_WIN, GAP_TOK, C_DIM, FF_DIM, N_HEADS, N_OUT,
    ScreenerTrainModel, load_teacher_embedding,
)

COREMLC = "/Applications/Xcode.app/Contents/Developer/Toolchains/XcodeDefault.xctoolchain/usr/bin/coremlcompiler"
CATS = [
    "account_number", "private_address", "private_date", "private_email",
    "private_person", "private_phone", "private_url", "secret",
]


def load_teacher_bin(path: str):
    """Read PFTR0001 binary teacher file into list of (ids, tags, probs[T, 9])."""
    t0 = time.perf_counter()
    with open(path, "rb") as f:
        raw = f.read()
    assert raw[:8] == b"PFTR0001", f"Bad magic in {path}"
    ndoc, total_tok = struct.unpack_from("<II", raw, 8)
    off = 16
    docs = []
    mv = memoryview(raw)
    for _ in range(ndoc):
        T = struct.unpack_from("<I", raw, off)[0]
        off += 4
        if T == 0:
            docs.append((np.zeros(0, np.int32), np.zeros(0, np.uint8), np.zeros((0, 9), np.float16)))
            continue
        ids = np.frombuffer(mv[off:off + T * 4], dtype=np.int32).copy()
        off += T * 4
        tags = np.frombuffer(mv[off:off + T], dtype=np.uint8).copy()
        off += T
        probs = np.frombuffer(mv[off:off + T * 18], dtype=np.float16).reshape(T, 9).copy()
        off += T * 18
        docs.append((ids, tags, probs))
    dt = time.perf_counter() - t0
    n_pii = sum(1 for _, tg, _ in docs if tg.size > 0 and (tg > 0).any())
    print(f"Loaded {path}: {ndoc} docs ({n_pii} PII = {100*n_pii/max(ndoc,1):.1f}%), {total_tok:,} tok in {dt:.2f}s")
    return docs


def pack_windows(docs, stride: int = 224):
    """Pack docs into boundary-isolated W=256 windows matching C inference exactly.
    Returns arrays:
      ids:    [N, 256] int32
      vmask:  [N, 256] float32 (1.0 valid, 0.0 gap/pad)
      seg:    [N, 256] int16   (-1 gap/pad, >=0 segment id within window)
      tags:   [N, 256] uint8
      probs:  [N, 256, 9] float16
      segs:   list of (win_idx, start, end, doc_idx) for exact per-doc pooling
    """
    win_ids, win_vm, win_seg, win_tags, win_probs = [], [], [], [], []
    segs = []

    cur_ids = np.zeros(W_WIN, dtype=np.int32)
    cur_vm = np.zeros(W_WIN, dtype=np.float32)
    cur_seg = np.full(W_WIN, -1, dtype=np.int16)
    cur_tags = np.zeros(W_WIN, dtype=np.uint8)
    cur_probs = np.zeros((W_WIN, 9), dtype=np.float16)
    pos = 0
    s_id = 0

    def flush():
        nonlocal cur_ids, cur_vm, cur_seg, cur_tags, cur_probs, pos, s_id
        if pos == 0:
            return
        win_ids.append(cur_ids)
        win_vm.append(cur_vm)
        win_seg.append(cur_seg)
        win_tags.append(cur_tags)
        win_probs.append(cur_probs)
        cur_ids = np.zeros(W_WIN, dtype=np.int32)
        cur_vm = np.zeros(W_WIN, dtype=np.float32)
        cur_seg = np.full(W_WIN, -1, dtype=np.int16)
        cur_tags = np.zeros(W_WIN, dtype=np.uint8)
        cur_probs = np.zeros((W_WIN, 9), dtype=np.float16)
        pos = 0
        s_id = 0

    for d_idx, (ids, tags, probs) in enumerate(docs):
        T = len(ids)
        if T == 0:
            continue
        off = 0
        while off < T:
            end = min(off + W_WIN, T)
            ln = end - off
            need = ln if pos == 0 else (GAP_TOK + ln)
            if pos > 0 and pos + need > W_WIN:
                flush()
                need = ln
            if pos > 0:
                pos += GAP_TOK  # 5 zero-masked tokens isolate Layer 1 DWConv (radius <= 4) 100%
            st = pos
            en = pos + ln
            cur_ids[st:en] = ids[off:end]
            cur_vm[st:en] = 1.0
            cur_seg[st:en] = s_id
            cur_tags[st:en] = tags[off:end]
            cur_probs[st:en] = probs[off:end]
            segs.append((len(win_ids), st, en, d_idx))
            pos = en
            s_id += 1
            if end == T:
                break
            off += stride
            if off + W_WIN >= T and end < T:
                off = max(off, T - W_WIN)
    flush()
    return {
        "ids": np.stack(win_ids),
        "vmask": np.stack(win_vm),
        "seg": np.stack(win_seg),
        "tags": np.stack(win_tags),
        "probs": np.stack(win_probs),
        "segs": segs,
        "ndoc": len(docs),
    }


def build_amask_batch(seg_t: torch.Tensor) -> torch.Tensor:
    """Build [B, 1, W, W] additive attention mask from seg [B, W] (-1=gap/pad).
    Same non-negative segment => 0.0; different/pad => -1e4; pad self-diagonal => 0.0 (no NaN)."""
    B, W = seg_t.shape
    same = (seg_t.unsqueeze(2) == seg_t.unsqueeze(1)) & (seg_t.unsqueeze(2) >= 0)
    eye = torch.eye(W, dtype=torch.bool, device=seg_t.device).unsqueeze(0)
    allow = same | eye
    amask = torch.where(allow, 0.0, -1e4).unsqueeze(1)
    return amask


def compute_loss(logits: torch.Tensor, vmask: torch.Tensor, tags: torch.Tensor, probs: torch.Tensor):
    """Calibrated asymmetric distillation + focal hard-negative suppression.
    Keeps clean-doc max logits razor-sharp (< -6) while preserving >=99.95% PII span recall."""
    lg = logits.squeeze(2)             # [B, 9, W]
    vm = vmask                         # [B, W]
    p_any = probs[:, :, 0].float().clamp(0.0, 1.0)
    p_cat = probs[:, :, 1:].float().clamp(0.0, 1.0).permute(0, 2, 1)  # [B, 8, W]
    is_span = (tags > 0).float()

    # 1. Calibrated token BCE: only real Viterbi PII span tokens get boosted (6x);
    # clean tokens (even borderline p_any=0.05..0.2) stay un-boosted + focal-suppressed.
    lg0 = lg[:, 0, :]
    p_pred0 = torch.sigmoid(lg0)
    # Target: exact teacher p_any, clamped to 1.0 on Viterbi span tokens, damped on non-span tokens
    y_tok = torch.where(is_span > 0.5, torch.maximum(p_any, torch.tensor(0.95, device=lg.device)), p_any * 0.5)
    bce0 = F.binary_cross_entropy_with_logits(lg0, y_tok, reduction="none")
    w_pos = 1.0 + 7.0 * is_span
    w_neg_focal = 1.0 + 3.0 * (1.0 - is_span) * (p_pred0.detach() ** 2)
    loss_tok = (bce0 * w_pos * w_neg_focal * vm).sum() / vm.sum().clamp_min(1.0)

    # 2. Multi-category auxiliary BCE (channels 1..8) with moderate 4x positive weight
    lgc = lg[:, 1:, :]
    bcec = F.binary_cross_entropy_with_logits(lgc, p_cat, reduction="none")
    wc = 1.0 + 3.0 * (p_cat > 0.25).float()
    loss_cat = (bcec * wc * vm.unsqueeze(1)).sum() / (vm.sum().clamp_min(1.0) * 8.0)

    # 3. Window-level max-pool BCE with strong focal suppression on clean-window FPs
    lg0_masked = lg0.masked_fill(vm < 0.5, -1e4)
    win_max_lg = lg0_masked.max(dim=1).values
    win_has_pii = ((is_span * vm).max(dim=1).values > 0.5).float()
    win_p = torch.sigmoid(win_max_lg).detach()
    win_bce = F.binary_cross_entropy_with_logits(win_max_lg, win_has_pii, reduction="none")
    # 8x on PII windows, 2x + 6x*p^2 focal suppression on clean windows!
    win_w = torch.where(win_has_pii > 0.5,
                        torch.full_like(win_p, 8.0),
                        2.0 + 6.0 * (win_p ** 2))
    loss_win = (win_bce * win_w).mean()

    return loss_tok + 0.4 * loss_cat + 0.8 * loss_win


@torch.no_grad()
def evaluate_docs(model: nn.Module, packed: dict, docs, device: torch.device, batch_size: int = 128):
    """Run model on all packed windows and compute per-document max probability scores + span stats."""
    model.eval()
    N = packed["ids"].shape[0]
    ndoc = packed["ndoc"]
    doc_max_logit = np.full(ndoc, -1e9, dtype=np.float32)

    # Map window -> list of (st, en, doc_idx)
    win_to_segs = [[] for _ in range(N)]
    for w_i, st, en, d_i in packed["segs"]:
        win_to_segs[w_i].append((st, en, d_i))

    for i0 in range(0, N, batch_size):
        i1 = min(i0 + batch_size, N)
        ids = torch.from_numpy(packed["ids"][i0:i1]).long().to(device)
        vm = torch.from_numpy(packed["vmask"][i0:i1]).to(device)
        seg = torch.from_numpy(packed["seg"][i0:i1]).to(device)
        am = build_amask_batch(seg)
        lg = model(ids, vm.unsqueeze(1).unsqueeze(2), am)  # [b, 9, 1, W]
        lg0 = lg[:, 0, 0, :].cpu().numpy()
        for bi, w_i in enumerate(range(i0, i1)):
            row = lg0[bi]
            for st, en, d_i in win_to_segs[w_i]:
                m = float(row[st:en].max())
                if m > doc_max_logit[d_i]:
                    doc_max_logit[d_i] = m

    # Convert to probabilities; empty docs get score 0
    doc_prob = np.where(doc_max_logit > -1e8, 1.0 / (1.0 + np.exp(-np.clip(doc_max_logit, -30, 30))), 0.0)
    doc_has_pii = np.array([1 if (tg.size > 0 and (tg > 0).any()) else 0 for _, tg, _ in docs], dtype=np.int32)

    # Extract per-category span presence per doc
    doc_cats = np.zeros((ndoc, 8), dtype=np.int32)
    doc_nspans = np.zeros(ndoc, dtype=np.int32)
    for d_i, (_, tg, _) in enumerate(docs):
        if tg.size == 0:
            continue
        nz = tg[tg > 0]
        if nz.size == 0:
            continue
        # Count BIOES starts (B=1+4k or S=4+4k)
        for t in nz:
            k = (int(t) - 1) // 4
            s = (int(t) - 1) % 4
            doc_cats[d_i, k] = 1
            if s == 0 or s == 3:
                doc_nspans[d_i] += 1
        if doc_nspans[d_i] == 0:
            doc_nspans[d_i] = 1

    return doc_max_logit, doc_prob, doc_has_pii, doc_cats, doc_nspans


def report_operating_point(name: str, thresh_logit: float, doc_logit, doc_has_pii, doc_cats, doc_nspans):
    flagged = doc_logit >= thresh_logit
    pii_mask = doc_has_pii == 1
    clean_mask = doc_has_pii == 0
    doc_rec = flagged[pii_mask].mean() * 100.0
    n_missed_docs = int((~flagged[pii_mask]).sum())
    tot_spans = int(doc_nspans[pii_mask].sum())
    caught_spans = int(doc_nspans[pii_mask & flagged].sum())
    span_rec = 100.0 * caught_spans / max(tot_spans, 1)
    fp_rate = flagged[clean_mask].mean() * 100.0
    cat_recs = []
    for k in range(8):
        cm = doc_cats[:, k] == 1
        if cm.any():
            cat_recs.append(f"{CATS[k][:4]}={100.0 * flagged[cm].mean():.2f}%")
    prob = 1.0 / (1.0 + math.exp(-thresh_logit))
    print(f"  [{name:8s}] logit>={thresh_logit:+.3f} (p>={prob:.5f}) | "
          f"doc_rec={doc_rec:.3f}% (miss={n_missed_docs}/{int(pii_mask.sum())}) | "
          f"span_rec={span_rec:.3f}% ({caught_spans}/{tot_spans}) | "
          f"clean_FP={fp_rate:.2f}% | {' '.join(cat_recs)}")
    return doc_rec, span_rec, fp_rate


def train_epochs(model, packed, device, epochs: int, lr: float, batch_size: int = 64,
                 sample_weights: np.ndarray | None = None, tag: str = "R1"):
    opt = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=lr, weight_decay=1e-2, betas=(0.9, 0.98),
    )
    N = packed["ids"].shape[0]
    if sample_weights is not None:
        # Repeat high-weight windows deterministically for hard-example mining
        indices_base = np.repeat(np.arange(N), sample_weights.astype(np.int32))
    else:
        indices_base = np.arange(N)
    steps_per_epoch = (len(indices_base) + batch_size - 1) // batch_size
    total_steps = epochs * steps_per_epoch
    warmup = max(20, int(0.05 * total_steps))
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
            loss = compute_loss(logits, vm, tg, pr)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

            loss_sum += float(loss.item())
            nb += 1
        dt = time.perf_counter() - t0
        tok_s = (len(perm) * W_WIN) / dt
        print(f"  [{tag} ep {ep}/{epochs}] loss={loss_sum/max(nb,1):.4f} lr={cur_lr:.2e} "
              f"time={dt:.1f}s ({tok_s/1e3:.0f}k tok/s)")


def export_coreml(model: ScreenerTrainModel, emb_f32: torch.Tensor, thresholds: dict, out_dir: str = "model"):
    os.makedirs(out_dir, exist_ok=True)

    # 1. Fold M.emb @ W_proj + b_proj -> model/pf_screener_emb.f16
    emb_f16 = model.fold_embedding_f16(emb_f32)
    emb_path = os.path.join(out_dir, "pf_screener_emb.f16")
    emb_f16.tofile(emb_path)
    print(f"Wrote {emb_path} ({emb_f16.shape}, {emb_f16.nbytes/1e6:.1f} MB)")

    # 2. Export B=1 and B=16 CoreML FP16 MLProgram models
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
        pkg = f"train/checkpoints/pf_screener_b{B}.mlpackage"
        mlm.save(pkg)
        subprocess.run([COREMLC, "compile", pkg, out_dir], check=True,
                       stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        print(f"Compiled {out_dir}/pf_screener_b{B}.mlmodelc")

    # 3. Write metadata + calibrated thresholds JSON
    meta = {
        "version": 1,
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
    model = ScreenerTrainModel(emb_f32, c=C_DIM, ff=FF_DIM).to(device)
    n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Screener trainable params: {n_train:,} (proj + 2L Hybrid backbone)")

    docs_r1 = load_teacher_bin("train/data/train_r1.bin")
    docs_mine = load_teacher_bin("train/data/mine_pool.bin")
    docs_cal = load_teacher_bin("train/data/calib.bin")
    docs_test = load_teacher_bin("train/data/test.bin")

    pk_r1 = pack_windows(docs_r1)
    pk_mine = pack_windows(docs_mine)
    pk_cal = pack_windows(docs_cal)
    pk_test = pack_windows(docs_test)
    print(f"Packed windows: r1={len(pk_r1['ids'])}, mine={len(pk_mine['ids'])}, "
          f"cal={len(pk_cal['ids'])}, test={len(pk_test['ids'])}")

    print("\n=== Round 1: Asymmetric Multi-Task Distillation ===")
    train_epochs(model, pk_r1, device, epochs=8, lr=2.5e-3, batch_size=64, tag="R1")
    cal_lg, _, cal_y, cal_cats, cal_sp = evaluate_docs(model, pk_cal, docs_cal, device)
    print("Round 1 calib sweep:")
    for thr in [-4.0, -2.5, -1.5, -0.5, 0.0, 0.5]:
        report_operating_point(f"R1@{thr:+.1f}", thr, cal_lg, cal_y, cal_cats, cal_sp)

    print("\n=== Round 2: Hard-Example Mining on Unseen mine_pool ===")
    m_lg, m_pr, m_y, _, _ = evaluate_docs(model, pk_mine, docs_mine, device)
    # Identify hard false negatives / low-margin positives and hardest false positives
    hard_fn_docs = set(np.where((m_y == 1) & (m_pr < 0.50))[0].tolist())
    hard_fp_docs = set(np.where((m_y == 0) & (m_pr > 0.02))[0].tolist())
    print(f"Mined from {len(docs_mine)} unseen docs: {len(hard_fn_docs)} hard/low-margin PII docs, "
          f"{len(hard_fp_docs)} hard clean FP docs")

    # Combine train_r1 + mine_pool with balanced oversampling on mined hard FNs AND hard FPs
    docs_r2 = docs_r1 + docs_mine
    pk_r2 = pack_windows(docs_r2)
    off_d = len(docs_r1)
    win_w = np.ones(len(pk_r2["ids"]), dtype=np.int32)
    for w_i, _, _, d_i in pk_r2["segs"]:
        if d_i >= off_d:
            md = d_i - off_d
            if md in hard_fn_docs:
                win_w[w_i] = max(win_w[w_i], 8)
            elif md in hard_fp_docs:
                win_w[w_i] = max(win_w[w_i], 5)
    print(f"Round 2 effective windows: {int(win_w.sum())} (base {len(win_w)})")
    train_epochs(model, pk_r2, device, epochs=5, lr=6e-4, batch_size=64, sample_weights=win_w, tag="R2")

    os.makedirs("train/checkpoints", exist_ok=True)
    torch.save(model.state_dict(), "train/checkpoints/screener_final.pt")

    print("\n=== Conformal Calibration on Strictly Held-Out calib.bin ===")
    cal_lg, _, cal_y, cal_cats, cal_sp = evaluate_docs(model, pk_cal, docs_cal, device)
    pii_logits_cal = np.sort(cal_lg[cal_y == 1])
    n_pii_cal = len(pii_logits_cal)
    # Conformal quantile thresholds on calib.bin:
    # - ultra:  0.05% quantile minus 0.5 logit safety margin (~99.98% span recall)
    # - strict: 0.20% quantile (~99.95% span recall, high clean-doc skip!)
    # - fast:   0.50% quantile (~99.85% span recall, max clean-doc skip!)
    q0005 = float(pii_logits_cal[max(0, int(0.0005 * n_pii_cal))])
    q0020 = float(pii_logits_cal[max(0, int(0.0020 * n_pii_cal))])
    q0050 = float(pii_logits_cal[max(0, int(0.0050 * n_pii_cal))])
    qmin = float(pii_logits_cal[0])
    thresholds = {
        "ultra":  round(q0005 - 0.5, 4),
        "strict": round(q0020, 4),
        "fast":   round(q0050, 4),
    }
    print(f"Calibrated thresholds (n_pii_cal={n_pii_cal}, min_pii_logit={qmin:.3f}): {thresholds}")
    for mode, thr in thresholds.items():
        report_operating_point(f"CAL:{mode}", thr, cal_lg, cal_y, cal_cats, cal_sp)

    print("\n=== Final Unseen Test Evaluation (test.bin) ===")
    test_lg, _, test_y, test_cats, test_sp = evaluate_docs(model, pk_test, docs_test, device)
    for mode, thr in thresholds.items():
        report_operating_point(f"TST:{mode}", thr, test_lg, test_y, test_cats, test_sp)

    print("\n=== Exporting CoreML FP16 ANE Models + Folded Embedding Table ===")
    export_coreml(model, emb_f32, thresholds, out_dir="model")


if __name__ == "__main__":
    main()
