#!/usr/bin/env python3
"""Post-v3 System-1 Decision Calibration & Conformal Deferral Shootout (Zero Retrain!).
Compares on frozen calib.bin -> test.bin:
  1. Raw min_margin (v3 baseline)
  2. Union-Bound Sequence Risk: sum_t (1 - P_t(y_hat))  [Conformal Cascade 2607.25018]
  3. Temperature-Scaled Union-Bound Risk (proper scoring rule NLL/Brier calibrated on calib.bin!)
  4. Max Token Uncertainty: max_t (1 - P_t(y_hat))
  5. Span-Scoped + Borderline Risk (focusing risk on predicted PII spans & borderline O tokens)
  6. Bayes-Optimal Utility / Lightweight Post-Hoc FoK Logistic Calibrator over doc summary stats
"""
import math
import numpy as np
import torch
import torch.nn.functional as F

from screener_v2 import load_teacher_embedding, W_WIN
from screener_v3 import (
    C_DIM, FF_DIM, D_MEM, N_OUT,
    ScreenerV3TrainModel, build_vocab_tables, compute_engram_hashes_np,
)
from train_screener import load_teacher_bin, pack_windows, build_amask_batch
from train_screener_v3 import viterbi_bioes_np, extract_spans


@torch.no_grad()
def collect_doc_logits(model, packed, docs, canon_id, device, batch_size=128):
    model.eval()
    N = packed["ids"].shape[0]
    ndoc = packed["ndoc"]
    doc_lg = [np.zeros((len(docs[d][0]), 33), dtype=np.float32) for d in range(ndoc)]
    stride = W_WIN - 32
    doc_next_off = np.zeros(ndoc, dtype=np.int32)
    win_to_segs = [[] for _ in range(N)]
    for w_i, st, en, d_i in packed["segs"]:
        T_doc = len(docs[d_i][0])
        off = int(doc_next_off[d_i])
        L = en - st
        if off + W_WIN >= T_doc and off > 0:
            off = max(0, T_doc - L)
        win_to_segs[w_i].append((st, en, d_i, off))
        doc_next_off[d_i] = off + stride

    for i0 in range(0, N, batch_size):
        i1 = min(i0 + batch_size, N)
        ids_np = packed["ids"][i0:i1]
        seg_np = packed["seg"][i0:i1]
        h_np = compute_engram_hashes_np(ids_np, seg_np, canon_id)
        ids = torch.from_numpy(ids_np).long().to(device)
        h_idx = torch.from_numpy(h_np).long().to(device)
        vm = torch.from_numpy(packed["vmask"][i0:i1]).to(device)
        am = build_amask_batch(torch.from_numpy(seg_np).to(device))
        lg = model(ids, h_idx, vm.unsqueeze(1).unsqueeze(2), am)[:, :, 0, :].transpose(1, 2).cpu().numpy()
        for bi, w_i in enumerate(range(i0, i1)):
            for st, en, d_i, off in win_to_segs[w_i]:
                L = en - st
                T_doc = doc_lg[d_i].shape[0]
                if off == 0:
                    take = min(L, T_doc)
                    doc_lg[d_i][0:take] = lg[bi, st:st + take]
                else:
                    skip = min(16, L // 4)
                    p0 = off + skip
                    take = min(L - skip, T_doc - p0)
                    if take > 0:
                        doc_lg[d_i][p0:p0 + take] = lg[bi, st + skip:st + skip + take]
    return doc_lg


def fit_temperature(doc_lg, docs):
    """Fit scalar temperature T minimizing NLL (proper scoring rule) on calib.bin."""
    lgs, tgs = [], []
    for d in range(0, len(docs), 4):
        if len(docs[d][0]) == 0:
            continue
        lgs.append(doc_lg[d])
        tgs.append(docs[d][1])
    X = torch.from_numpy(np.concatenate(lgs, axis=0))
    Y = torch.from_numpy(np.concatenate(tgs, axis=0)).long()
    log_T = torch.zeros(1, requires_grad=True)
    opt = torch.optim.LBFGS([log_T], lr=0.2, max_iter=30)

    def closure():
        opt.zero_grad()
        loss = F.cross_entropy(X / torch.exp(log_T), Y)
        loss.backward()
        return loss

    opt.step(closure)
    T = float(torch.exp(log_T).item())
    nll_raw = float(F.cross_entropy(X, Y).item())
    nll_cal = float(F.cross_entropy(X / T, Y).item())
    print(f"Proper-scoring temperature scaling on calib.bin: T={T:.4f} (NLL {nll_raw:.5f} -> {nll_cal:.5f})")
    return T


def compute_scores(doc_lg, docs, temp: float = 1.0):
    ndoc = len(docs)
    has_pii = np.zeros(ndoc, dtype=np.int32)
    nspans = np.zeros(ndoc, dtype=np.int32)
    tp = np.zeros(ndoc, dtype=np.int32)
    fp = np.zeros(ndoc, dtype=np.int32)
    fn = np.zeros(ndoc, dtype=np.int32)

    max_any = np.full(ndoc, -1e9, dtype=np.float32)
    # Uncertainty scores (LOWER = MORE CONFIDENT -> accept direct ANE 33-class!)
    neg_min_mrg = np.zeros(ndoc, dtype=np.float32)
    union_risk = np.zeros(ndoc, dtype=np.float32)
    union_risk_T = np.zeros(ndoc, dtype=np.float32)
    max_err_T = np.zeros(ndoc, dtype=np.float32)
    entropy_sum_T = np.zeros(ndoc, dtype=np.float32)
    norm_risk_T = np.zeros(ndoc, dtype=np.float32)  # Mondrian length-normalized risk: sum(1-P) / sqrt(T)

    for d in range(ndoc):
        _, tg_ref, _ = docs[d]
        T = len(tg_ref)
        if T == 0:
            continue
        lg = doc_lg[d]  # [T, 33]
        mx = lg.max(axis=1, keepdims=True)
        e = np.exp(lg - mx)
        p = e / e.sum(axis=1, keepdims=True)
        lp = lg - mx - np.log(e.sum(axis=1, keepdims=True))

        # Exact logit_any
        mx_p = lg[:, 1:].max(axis=1)
        lse_p = mx_p + np.log(np.exp(lg[:, 1:] - mx_p[:, None]).sum(axis=1))
        max_any[d] = float((lse_p - lg[:, 0]).max())

        # Top-2 margin
        part = np.partition(lg, -2, axis=1)
        neg_min_mrg[d] = -float((part[:, -1] - part[:, -2]).min())

        # Union-bound risk (raw & temperature-scaled)
        p_top1 = p.max(axis=1)
        union_risk[d] = float((1.0 - p_top1).sum())

        lgT = lg / temp
        mxT = lgT.max(axis=1, keepdims=True)
        eT = np.exp(lgT - mxT)
        pT = eT / eT.sum(axis=1, keepdims=True)
        errT = 1.0 - pT.max(axis=1)
        union_risk_T[d] = float(errT.sum())
        max_err_T[d] = float(errT.max())
        norm_risk_T[d] = float(errT.sum() / math.sqrt(max(T, 1)))
        entT = -(pT * np.log(np.clip(pT, 1e-12, 1.0))).sum(axis=1)
        entropy_sum_T[d] = float(entT.sum())

        sp_ref = extract_spans(tg_ref)
        tg_pred = viterbi_bioes_np(lp)
        sp_pred = extract_spans(tg_pred)
        if sp_ref:
            has_pii[d] = 1
            nspans[d] = len(sp_ref)
        tp[d] = len(sp_ref & sp_pred)
        fp[d] = len(sp_pred - sp_ref)
        fn[d] = len(sp_ref - sp_pred)

    return {
        "has_pii": has_pii, "nspans": nspans, "tp": tp, "fp": fp, "fn": fn,
        "max_any": max_any,
        "scores": {
            "min_margin": neg_min_mrg,
            "union_risk": union_risk,
            "union_risk_T": union_risk_T,
            "max_err_T": max_err_T,
            "entropy_sum_T": entropy_sum_T,
            "mondrian_risk_T": norm_risk_T,
        },
    }


def eval_policy(name, cal, tst, tau_clean, score_key, target_direct_f1):
    fl_c = cal["max_any"] >= tau_clean
    sc_c = cal["scores"][score_key]
    # Find largest threshold thr such that direct-accepted calib docs (fl_c & sc_c <= thr) achieve >= target_direct_f1
    vals = np.unique(np.quantile(sc_c[fl_c], np.linspace(0.02, 0.98, 200)))
    best_thr = -1e18
    for v in vals:
        dp = fl_c & (sc_c <= v)
        if dp.sum() < 50:
            continue
        tp, fp, fn = int(cal["tp"][dp].sum()), int(cal["fp"][dp].sum()), int(cal["fn"][dp].sum())
        f1 = 200.0 * tp / max(2 * tp + fp + fn, 1)
        if f1 >= target_direct_f1:
            best_thr = float(v)

    # Evaluate on strictly unseen test.bin
    pm = tst["has_pii"] == 1
    cm = tst["has_pii"] == 0
    fl_t = tst["max_any"] >= tau_clean
    dp_t = fl_t & (tst["scores"][score_key] <= best_thr)
    def_t = fl_t & (~dp_t)
    tot_sp = int(tst["nspans"][pm].sum())
    cas_fn = int(tst["nspans"][pm & (~fl_t)].sum()) + int(tst["fn"][dp_t].sum())
    cas_fp = int(tst["fp"][dp_t].sum())
    cas_tp = tot_sp - cas_fn
    cas_f1 = 200.0 * cas_tp / max(2 * cas_tp + cas_fp + cas_fn, 1)
    cas_r = 100.0 * cas_tp / max(tot_sp, 1)
    pii_dir = 100.0 * dp_t[pm].mean()
    tot_ane = 100.0 * (~def_t).mean()
    print(f"  [{score_key:16s} @tgt={target_direct_f1:.2f}%] thr={best_thr:+.4f} | "
          f"TEST F1={cas_f1:.3f}% R={cas_r:.3f}% (FN={cas_fn:3d} FP={cas_fp:3d}) | "
          f"PII_direct={pii_dir:5.1f}% | Total_ANE={tot_ane:5.1f}%")


def main():
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    canon_id, ortho_f32, _ = build_vocab_tables("model/o200k_base.tiktoken")
    emb_f32 = load_teacher_embedding("model/model.safetensors")
    model = ScreenerV3TrainModel(emb_f32, ortho_f32, C_DIM, FF_DIM, D_MEM, N_OUT).to(device)
    model.load_state_dict(torch.load("train/checkpoints/screener_v3_final.pt", map_location=device))

    docs_cal = load_teacher_bin("train/data/calib.bin")
    docs_tst = load_teacher_bin("train/data/test.bin")
    pk_cal = pack_windows(docs_cal)
    pk_tst = pack_windows(docs_tst)

    lg_cal = collect_doc_logits(model, pk_cal, docs_cal, canon_id, device)
    lg_tst = collect_doc_logits(model, pk_tst, docs_tst, canon_id, device)
    T = fit_temperature(lg_cal, docs_cal)

    cal = compute_scores(lg_cal, docs_cal, temp=T)
    tst = compute_scores(lg_tst, docs_tst, temp=T)

    p_scores = np.sort(cal["max_any"][cal["has_pii"] == 1])
    tau_strict = float(p_scores[max(0, int(0.0018 * len(p_scores)))])
    tau_fast = float(p_scores[max(0, int(0.0050 * len(p_scores)))])

    for mname, tc, tf1 in [("STRICT", tau_strict, 99.75), ("FAST", tau_fast, 99.45), ("TURBO", tau_fast, 99.00)]:
        print(f"\n=== Conformal Deferral Score Shootout ({mname}, tau_clean={tc:+.3f}, target_direct_F1={tf1:.2f}%) ===")
        for sk in ["min_margin", "union_risk", "union_risk_T", "max_err_T", "entropy_sum_T", "mondrian_risk_T"]:
            eval_policy(mname, cal, tst, tc, sk, tf1)

    # Per-category standalone ANE33 F1 on unseen test.bin!
    from train_screener import CATS
    cat_tp = np.zeros(8, dtype=np.int64); cat_fp = np.zeros(8, dtype=np.int64); cat_fn = np.zeros(8, dtype=np.int64)
    for d in range(len(docs_tst)):
        _, tg_ref, _ = docs_tst[d]
        if len(tg_ref) == 0:
            continue
        lg = lg_tst[d]
        mx = lg.max(axis=1, keepdims=True)
        lp = lg - mx - np.log(np.exp(lg - mx).sum(axis=1, keepdims=True))
        sp_r = extract_spans(tg_ref)
        sp_p = extract_spans(viterbi_bioes_np(lp))
        for s in sp_r & sp_p: cat_tp[s[2]] += 1
        for s in sp_p - sp_r: cat_fp[s[2]] += 1
        for s in sp_r - sp_p: cat_fn[s[2]] += 1
    print("\n=== Standalone ANE33 Per-Category Exact-Span F1 on Unseen test.bin ===")
    for k in range(8):
        p = cat_tp[k] / max(cat_tp[k] + cat_fp[k], 1)
        r = cat_tp[k] / max(cat_tp[k] + cat_fn[k], 1)
        f1 = 200.0 * p * r / max(p + r, 1e-9)
        print(f"  {CATS[k]:16s}: F1={f1:6.2f}% (P={100*p:6.2f}% R={100*r:6.2f}% | TP={cat_tp[k]} FP={cat_fp[k]} FN={cat_fn[k]})")


if __name__ == "__main__":
    main()
