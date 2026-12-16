#!/usr/bin/env python3
"""NestOne (arXiv:2611.16321) Intermediate-Layer Coda + Stopping Gate Probe on pf's 8-layer 1.5B MoE.
Dumps frozen hidden states h_L at layers L in {3, 4, 5, 6} for calib.txt & test.txt (5000 docs each),
trains a tiny Coda Head (Linear 43KB vs MLP 350KB) on calib, and evaluates exact-span F1 & early-exit rate on test!"""
import os
import subprocess
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from train_screener import load_teacher_bin
from train_screener_v3 import viterbi_bioes_np, extract_spans

D = 640
TMP = "train/data/nestone_tmp"


def dump_hidden(txt_path: str, L: int, out_path: str):
    if os.path.exists(out_path):
        os.remove(out_path)
    env = dict(os.environ, PF_MAX_LAYER=str(L), PF_DUMP_H=out_path)
    t0 = time.time()
    subprocess.run(["./pf", "--cpu", "--no-screen", "--lines", "-f", txt_path],
                   env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)
    dt = time.time() - t0
    arr = np.fromfile(out_path, dtype=np.float16).reshape(-1, D)
    print(f"  Dumped L={L} {txt_path}: {arr.shape} ({arr.nbytes/1e6:.1f} MB) in {dt:.1f}s")
    return arr


def flatten_tags(docs):
    offs = [0]
    tgs = []
    for ids, tg, _ in docs:
        tgs.append(tg)
        offs.append(offs[-1] + len(tg))
    return np.concatenate(tgs), offs


class RMSNorm1D(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.w = nn.Parameter(torch.ones(d))
    def forward(self, x):
        return x * torch.rsqrt((x * x).mean(dim=-1, keepdim=True) + 1e-5) * self.w


def train_and_eval_coda(L: int, X_tr: np.ndarray, y_tr: np.ndarray,
                        X_te: np.ndarray, docs_te, offs_te, device, kind="mlp"):
    if kind == "linear":
        head = nn.Sequential(RMSNorm1D(D), nn.Linear(D, 33)).to(device)
    else:
        head = nn.Sequential(RMSNorm1D(D), nn.Linear(D, 256), nn.SiLU(), nn.Linear(256, 33)).to(device)
    nparams = sum(p.numel() for p in head.parameters())

    N = len(y_tr)
    X_tr_t = torch.from_numpy(X_tr).to(device)
    y_tr_t = torch.from_numpy(y_tr).long().to(device)
    opt = torch.optim.AdamW(head.parameters(), lr=3e-3, weight_decay=1e-3)
    bs = 8192
    for ep in range(6):
        perm = torch.randperm(N, device=device)
        for i0 in range(0, N, bs):
            idx = perm[i0:i0 + bs]
            xb = X_tr_t[idx].float()
            yb = y_tr_t[idx]
            lg = head(xb)
            ce = F.cross_entropy(lg, yb, reduction="none")
            w = 1.0 + 4.0 * (yb > 0).float()
            loss = (ce * w).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()

    # Predict on test
    head.eval()
    N_te = X_te.shape[0]
    lg_te = np.empty((N_te, 33), dtype=np.float32)
    with torch.no_grad():
        for i0 in range(0, N_te, 16384):
            i1 = min(i0 + 16384, N_te)
            xb = torch.from_numpy(X_te[i0:i1]).to(device).float()
            lg_te[i0:i1] = head(xb).cpu().numpy()

    # Evaluate exact-span F1 + NestOne early-exit rate (using min_margin per doc!)
    ndoc = len(docs_te)
    tp = fp = fn = exact = 0
    doc_mrg = np.zeros(ndoc, dtype=np.float32)
    doc_tp = np.zeros(ndoc, dtype=np.int32)
    doc_fp = np.zeros(ndoc, dtype=np.int32)
    doc_fn = np.zeros(ndoc, dtype=np.int32)
    doc_n = np.zeros(ndoc, dtype=np.int32)

    for d in range(ndoc):
        s0, s1 = offs_te[d], offs_te[d + 1]
        _, tg_ref, _ = docs_te[d]
        if s1 == s0:
            exact += 1
            doc_mrg[d] = 99.0
            continue
        lg = lg_te[s0:s1]
        mx = lg.max(axis=1, keepdims=True)
        lp = lg - mx - np.log(np.exp(lg - mx).sum(axis=1, keepdims=True))
        part = np.partition(lg, -2, axis=1)
        doc_mrg[d] = float((part[:, -1] - part[:, -2]).min())
        sp_r = extract_spans(tg_ref)
        sp_p = extract_spans(viterbi_bioes_np(lp))
        doc_n[d] = len(sp_r)
        doc_tp[d] = len(sp_r & sp_p)
        doc_fp[d] = len(sp_p - sp_r)
        doc_fn[d] = len(sp_r - sp_p)
        tp += doc_tp[d]; fp += doc_fp[d]; fn += doc_fn[d]
        if doc_fp[d] == 0 and doc_fn[d] == 0:
            exact += 1

    f1 = 200.0 * tp / max(2 * tp + fp + fn, 1)
    # Check NestOne early-exit coverage at 99.8% and 99.5% cascade F1 (remaining docs continue to L=8 -> 0 error!)
    tot_sp = int(doc_n.sum())
    ex998 = ex995 = 0.0
    for thr in np.linspace(1.0, 12.0, 111):
        ex_m = doc_mrg >= thr
        cfn = int(doc_fn[ex_m].sum())
        cfp = int(doc_fp[ex_m].sum())
        ctp = tot_sp - cfn
        cf1 = 200.0 * ctp / max(2 * ctp + cfp + cfn, 1)
        cov = 100.0 * ex_m.mean()
        if cf1 >= 99.80 and cov > ex998: ex998 = cov
        if cf1 >= 99.50 and cov > ex995: ex995 = cov
    print(f"  [NestOne L={L}/8 {kind:6s} ({nparams*2/1e3:5.1f}KB)] standalone F1={f1:6.2f}% exact={100*exact/ndoc:5.2f}% | "
          f"Early-Exit @99.8% F1: {ex998:5.1f}% | @99.5% F1: {ex995:5.1f}% (speedup={(8.0/(L + (8-L)*(1-ex998/100))):.2f}x / {(8.0/(L + (8-L)*(1-ex995/100))):.2f}x)")


def main():
    os.makedirs(TMP, exist_ok=True)
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    docs_cal = load_teacher_bin("train/data/calib.bin")
    docs_tst = load_teacher_bin("train/data/test.bin")
    y_cal, offs_cal = flatten_tags(docs_cal)
    y_tst, offs_tst = flatten_tags(docs_tst)

    for L in [3, 4, 5, 6]:
        print(f"\n=== NestOne Probe: Layer {L}/8 (compute = {100*L/8:.1f}%) ===")
        X_cal = dump_hidden("train/data/calib.txt", L, f"{TMP}/cal_L{L}.f16")
        X_tst = dump_hidden("train/data/test.txt", L, f"{TMP}/tst_L{L}.f16")
        assert X_cal.shape[0] == len(y_cal), f"len mismatch {X_cal.shape[0]} vs {len(y_cal)}"
        assert X_tst.shape[0] == len(y_tst), f"len mismatch {X_tst.shape[0]} vs {len(y_tst)}"
        train_and_eval_coda(L, X_cal, y_cal, X_tst, docs_tst, offs_tst, device, "linear")
        train_and_eval_coda(L, X_cal, y_cal, X_tst, docs_tst, offs_tst, device, "mlp")
        os.remove(f"{TMP}/cal_L{L}.f16")
        os.remove(f"{TMP}/tst_L{L}.f16")


if __name__ == "__main__":
    main()
