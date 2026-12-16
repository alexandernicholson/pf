#!/usr/bin/env python3
"""Train Screener v3: Engram + Chorus + FactorEngram + Folded Ortho Prior + 33-Class BIOES Conformal Cascade.
Trains on all 45.4M teacher-labeled tokens (33-class Viterbi BIOES tags + 9-ch continuous teacher probabilities),
calibrates two-sided Conformal Selective Deferral (clean-skip AND direct-PII fast-exit) strictly on calib.bin,
evaluates apples-to-apples on frozen test.bin, and exports CoreML FP16 + INT8-quantized Engram tables."""
import json
import math
import os
import subprocess
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import coremltools as ct
import coremltools.optimize.coreml as cto

from screener_v2 import load_teacher_embedding, W_WIN
from screener_v3 import (
    VOCAB, C_DIM, FF_DIM, D_MEM, N_OUT, ENGRAM_SLOTS,
    ScreenerV3TrainModel, build_vocab_tables, compute_engram_hashes_np, logit_any_from_33,
)
from train_screener import (
    load_teacher_bin, pack_windows, build_amask_batch, COREMLC, CATS, GAP_TOK,
)

# Exact legal BIOES Viterbi transitions matching pf.c
_CLOSED = np.array([0] + [3 + 4 * k for k in range(8)] + [4 + 4 * k for k in range(8)], dtype=np.int32)
_VT_START = np.full(33, -1e9, dtype=np.float32)
_VT_END = np.full(33, -1e9, dtype=np.float32)
_VT_START[0] = 0.0
_VT_END[0] = 0.0
for _k in range(8):
    _VT_START[1 + 4 * _k] = 0.0  # B
    _VT_START[4 + 4 * _k] = 0.0  # S
    _VT_END[3 + 4 * _k] = 0.0    # E
    _VT_END[4 + 4 * _k] = 0.0    # S


def viterbi_bioes_np(lp: np.ndarray) -> np.ndarray:
    """Exact sparse BIOES Viterbi decoder matching pf.c on log-probs [T, 33] -> tags uint8[T]."""
    T = lp.shape[0]
    if T == 0:
        return np.zeros(0, dtype=np.uint8)
    # Exact fast-path: all-O transitions cost 0 and all other transitions <= 0, so if O wins every token it's globally optimal.
    if (lp.argmax(axis=1) == 0).all():
        return np.zeros(T, dtype=np.uint8)
    s0 = lp[0] + _VT_START
    bp = np.zeros((T, 33), dtype=np.uint8)
    for t in range(1, T):
        l = lp[t]
        ci = _CLOSED[int(np.argmax(s0[_CLOSED]))]
        bc = s0[ci]
        s1 = np.empty(33, dtype=np.float32)
        s1[0] = bc + l[0]
        bp[t, 0] = ci
        for k in range(8):
            bi = 1 + 4 * k
            pk = bi + 1 if s0[bi + 1] > s0[bi] else bi
            pv = s0[pk]
            s1[bi] = bc + l[bi];         bp[t, bi] = ci
            s1[bi + 1] = pv + l[bi + 1]; bp[t, bi + 1] = pk
            s1[bi + 2] = pv + l[bi + 2]; bp[t, bi + 2] = pk
            s1[bi + 3] = bc + l[bi + 3]; bp[t, bi + 3] = ci
        s0 = s1
    s0 = s0 + _VT_END
    out = np.empty(T, dtype=np.uint8)
    cur = int(np.argmax(s0))
    out[T - 1] = cur
    for t in range(T - 1, 0, -1):
        cur = int(bp[t, cur])
        out[t - 1] = cur
    return out


def extract_spans(tags: np.ndarray):
    """Return set of (start, end, cat) spans from BIOES uint8 tags."""
    spans = set()
    T = len(tags)
    i = 0
    while i < T:
        v = int(tags[i])
        if v == 0:
            i += 1
            continue
        cat = (v - 1) // 4
        st = (v - 1) % 4
        if st == 3:  # S
            spans.add((i, i + 1, cat))
            i += 1
        elif st == 0:  # B
            j = i + 1
            while j < T:
                vj = int(tags[j])
                if vj > 0 and (vj - 1) // 4 == cat and (vj - 1) % 4 in (1, 2):
                    j += 1
                    if (vj - 1) % 4 == 2:
                        break
                else:
                    break
            spans.add((i, j, cat))
            i = j
        else:
            spans.add((i, i + 1, cat))
            i += 1
    return spans


def batch_loss_v3(logits: torch.Tensor, tags: torch.Tensor, pr: torch.Tensor, vm: torch.Tensor) -> torch.Tensor:
    """Combined 33-class BIOES CE + continuous teacher soft-prob distillation + window pairwise AUC margin."""
    # logits: [B, 33, 1, W], tags: [B, W] long, pr: [B, W, 9] float32, vm: [B, W] float32
    lg = logits[:, :, 0, :]                              # [B, 33, W]
    log_p = F.log_softmax(lg, dim=1)                     # [B, 33, W]
    p_all = torch.exp(log_p)                             # [B, 33, W]

    # 1. Weighted 33-class exact BIOES token Cross-Entropy
    ce_tok = F.nll_loss(log_p, tags, reduction="none")   # [B, W]
    is_pos = (tags > 0)
    is_bnd = is_pos & (((tags - 1) % 4 != 1))            # B, E, S boundaries
    p_any_t = pr[:, :, 0]
    w_ce = torch.ones_like(ce_tok)
    w_ce = w_ce + 1.5 * ((~is_pos) & (p_any_t > 0.03)).float()
    w_ce = w_ce + 3.0 * is_pos.float() + 2.0 * is_bnd.float()
    loss_ce33 = (ce_tok * w_ce * vm).sum() / vm.sum().clamp_min(1.0)

    # 2. Exact soft binary distillation on logit_any = logsumexp(lg[1:]) - lg[0]
    lg_any = torch.logsumexp(lg[:, 1:, :], dim=1) - lg[:, 0, :]  # [B, W]
    bce_any = F.binary_cross_entropy_with_logits(lg_any, p_any_t, reduction="none")
    w_any = 1.0 + 6.0 * (p_any_t > 0.05).float()
    # Mild focal penalty on confident clean false positives
    p_pred_any = torch.sigmoid(lg_any)
    clean_fp_pen = ((p_any_t < 0.01).float() * (p_pred_any ** 2))
    loss_any = ((bce_any * w_any + 1.5 * clean_fp_pen) * vm).sum() / vm.sum().clamp_min(1.0)

    # 3. Per-category marginalized probability distillation (8 categories)
    p_cat_s = p_all[:, 1:, :].view(lg.shape[0], 8, 4, lg.shape[2]).sum(dim=2).transpose(1, 2)  # [B, W, 8]
    p_cat_t = pr[:, :, 1:]                                                                      # [B, W, 8]
    bce_cat = F.binary_cross_entropy(p_cat_s.clamp(1e-6, 1.0 - 1e-6), p_cat_t.clamp(0.0, 1.0), reduction="none")
    loss_cat = (bce_cat.mean(dim=2) * (1.0 + 5.0 * (p_any_t > 0.05).float()) * vm).sum() / vm.sum().clamp_min(1.0)

    # 4. Window-level pairwise AUC margin loss (separates clean vs PII windows)
    lg_masked = lg_any.masked_fill(vm < 0.5, -30.0)
    win_max = lg_masked.max(dim=1).values
    win_has_pii = (p_any_t.masked_fill(vm < 0.5, 0.0).max(dim=1).values > 0.25)
    pos_s = win_max[win_has_pii]
    neg_s = win_max[~win_has_pii]
    if pos_s.numel() > 0 and neg_s.numel() > 0:
        k = min(pos_s.numel(), neg_s.numel())
        diff = pos_s[:k].unsqueeze(1) - neg_s[:k].unsqueeze(0)
        loss_auc = F.softplus(4.0 - diff).mean()
    else:
        loss_auc = torch.zeros((), device=logits.device)

    return loss_ce33 + 0.8 * loss_any + 0.6 * loss_cat + 0.35 * loss_auc


def train_epoch(model, packed, canon_id, opt, sched, device, batch_size=128, tag="", sample_idx=None):
    model.train()
    if sample_idx is None:
        N = packed["ids"].shape[0]
        perm = np.random.permutation(N)
    else:
        perm = sample_idx[np.random.permutation(len(sample_idx))]
        N = len(perm)
    t0 = time.time()
    tot_loss = 0.0
    n_steps = 0
    for i0 in range(0, N, batch_size):
        idx = perm[i0:i0 + batch_size]
        if len(idx) < 4:
            continue
        ids_np = packed["ids"][idx]
        seg_np = packed["seg"][idx]
        h_np = compute_engram_hashes_np(ids_np, seg_np, canon_id)

        ids = torch.from_numpy(ids_np).long().to(device)
        h_idx = torch.from_numpy(h_np).long().to(device)
        tags = torch.from_numpy(packed["tags"][idx]).long().to(device)
        pr = torch.from_numpy(packed["probs"][idx].astype(np.float32)).to(device)
        vm = torch.from_numpy(packed["vmask"][idx]).to(device)
        seg = torch.from_numpy(seg_np).to(device)
        am = build_amask_batch(seg)

        opt.zero_grad(set_to_none=True)
        logits = model(ids, h_idx, vm.unsqueeze(1).unsqueeze(2), am)
        loss = batch_loss_v3(logits, tags, pr, vm)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if sched is not None:
            sched.step()
        tot_loss += float(loss.item())
        n_steps += 1
    dt = time.time() - t0
    toks = N * W_WIN
    print(f"  [{tag}] loss={tot_loss / max(n_steps, 1):.4f} lr={opt.param_groups[0]['lr']:.2e} "
          f"time={dt:.1f}s ({toks / max(dt, 1e-3) / 1e3:.0f}k tok/s)")


@torch.no_grad()
def eval_v3_full(model, packed, docs, canon_id, device, batch_size=128):
    """Evaluate BOTH clean-skip AND 33-class direct BIOES Viterbi + Conformal Cascade deferral on docs."""
    model.eval()
    N = packed["ids"].shape[0]
    ndoc = packed["ndoc"]

    doc_max_any = np.full(ndoc, -1e9, dtype=np.float32)
    doc_min_margin = np.full(ndoc, 1e9, dtype=np.float32)
    doc_lp = [np.zeros((len(docs[d][0]), 33), dtype=np.float32) for d in range(ndoc)]
    # Reconstruct exact doc_off per segment (matching pack_windows stride=W_WIN-32=224!)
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
        seg = torch.from_numpy(seg_np).to(device)
        am = build_amask_batch(seg)

        logits = model(ids, h_idx, vm.unsqueeze(1).unsqueeze(2), am)[:, :, 0, :]  # [b, 33, W]
        lp = F.log_softmax(logits, dim=1)                                          # [b, 33, W]
        lg_any = torch.logsumexp(logits[:, 1:, :], dim=1) - logits[:, 0, :]        # [b, W]
        top2 = torch.topk(logits, 2, dim=1).values                                 # [b, 2, W]
        margin = top2[:, 0, :] - top2[:, 1, :]                                     # [b, W]

        lp_np = lp.transpose(1, 2).cpu().numpy()   # [b, W, 33]
        any_np = lg_any.cpu().numpy()              # [b, W]
        mrg_np = margin.cpu().numpy()              # [b, W]

        for bi, w_i in enumerate(range(i0, i1)):
            for st, en, d_i, off in win_to_segs[w_i]:
                L = en - st
                T_doc = doc_lp[d_i].shape[0]
                if off == 0:
                    take = min(L, T_doc)
                    doc_lp[d_i][0:take] = lp_np[bi, st:st + take]
                else:
                    # Keep interior tokens (skip left 16-tok overlap edge where earlier window had fuller context)
                    skip = min(16, L // 4)
                    p0 = off + skip
                    take = min(L - skip, T_doc - p0)
                    if take > 0:
                        doc_lp[d_i][p0:p0 + take] = lp_np[bi, st + skip:st + skip + take]
                m_any = float(any_np[bi, st:en].max())
                if m_any > doc_max_any[d_i]:
                    doc_max_any[d_i] = m_any
                m_mrg = float(mrg_np[bi, st:en].min())
                if m_mrg < doc_min_margin[d_i]:
                    doc_min_margin[d_i] = m_mrg

    # Compute exact BIOES Viterbi span stats + doc metadata
    doc_has_pii = np.zeros(ndoc, dtype=np.int32)
    doc_exact_match = np.zeros(ndoc, dtype=np.int32)
    doc_nspans = np.zeros(ndoc, dtype=np.int32)
    doc_cats = np.zeros((ndoc, 8), dtype=np.int32)
    doc_tp = np.zeros(ndoc, dtype=np.int32)
    doc_fp = np.zeros(ndoc, dtype=np.int32)
    doc_fn = np.zeros(ndoc, dtype=np.int32)

    for d in range(ndoc):
        _, tg_ref, _ = docs[d]
        if tg_ref.size == 0:
            doc_exact_match[d] = 1
            continue
        sp_ref = extract_spans(tg_ref)
        tg_pred = viterbi_bioes_np(doc_lp[d])
        sp_pred = extract_spans(tg_pred)

        if len(sp_ref) > 0:
            doc_has_pii[d] = 1
            doc_nspans[d] = len(sp_ref)
            for _, _, c in sp_ref:
                doc_cats[d, c] = 1
        tp = len(sp_ref & sp_pred)
        fp = len(sp_pred - sp_ref)
        fn = len(sp_ref - sp_pred)
        doc_tp[d] = tp
        doc_fp[d] = fp
        doc_fn[d] = fn
        doc_exact_match[d] = 1 if (fp == 0 and fn == 0) else 0

    return {
        "max_any": doc_max_any,
        "min_margin": doc_min_margin,
        "has_pii": doc_has_pii,
        "exact_match": doc_exact_match,
        "nspans": doc_nspans,
        "cats": doc_cats,
        "tp": doc_tp,
        "fp": doc_fp,
        "fn": doc_fn,
    }


def summarize_v3(name: str, ev: dict, tau_clean: float, tau_direct: float = 1e9):
    """Report clean-skip, standalone ANE 33-class F1, AND full Conformal Cascade (clean-skip + direct-PII + defer)."""
    y = ev["has_pii"]
    pm = y == 1
    cm = y == 0
    flagged = ev["max_any"] >= tau_clean
    tot_sp = int(ev["nspans"][pm].sum())

    # 1. Clean-skip recall (as binary screener)
    doc_rec = flagged[pm].mean() * 100.0
    miss_doc = int((~flagged[pm]).sum())
    caught_sp = int(ev["nspans"][pm & flagged].sum())
    sp_rec = 100.0 * caught_sp / max(tot_sp, 1)
    clean_fp = flagged[cm].mean() * 100.0
    cat_s = " ".join(f"{CATS[k][:4]}={100*flagged[ev['cats'][:,k]==1].mean():.2f}%"
                     for k in range(8) if (ev["cats"][:, k] == 1).any())

    # 2. Standalone 33-class ANE span F1 on ALL docs
    tp_all, fp_all, fn_all = int(ev["tp"].sum()), int(ev["fp"].sum()), int(ev["fn"].sum())
    p_all = tp_all / max(tp_all + fp_all, 1)
    r_all = tp_all / max(tp_all + fn_all, 1)
    f1_all = 200.0 * p_all * r_all / max(p_all + r_all, 1e-9)

    # 3. Full Conformal Cascade (skip clean if max_any < tau_clean; direct ANE Viterbi if min_margin >= tau_direct; else defer to 1.5B teacher!)
    direct_pii = flagged & (ev["min_margin"] >= tau_direct)
    deferred = flagged & (~direct_pii)
    # Cascade errors: missed spans on skipped PII docs + ANE errors on direct-accepted docs (deferred docs have 0 error vs teacher!)
    cas_fn = int(ev["nspans"][pm & (~flagged)].sum()) + int(ev["fn"][direct_pii].sum())
    cas_fp = int(ev["fp"][direct_pii].sum())
    cas_tp = tot_sp - cas_fn
    cas_p = cas_tp / max(cas_tp + cas_fp, 1)
    cas_r = cas_tp / max(tot_sp, 1)
    cas_f1 = 200.0 * cas_p * cas_r / max(cas_p + cas_r, 1e-9)
    pii_direct_pct = 100.0 * direct_pii[pm].mean()
    clean_direct_pct = 100.0 * (~deferred[cm]).mean()
    overall_ane_pct = 100.0 * (~deferred).mean()

    print(f"  [{name:12s}] thr={tau_clean:+.3f} mrg>={tau_direct:4.2f} | "
          f"scr_spanR={sp_rec:.3f}% (miss={miss_doc}) cleanFP={clean_fp:.2f}% | "
          f"ANE33_F1={f1_all:.2f}% | "
          f"CASCADE: F1={cas_f1:.3f}% (R={100*cas_r:.3f}% FN={cas_fn} FP={cas_fp}) "
          f"PII_direct={pii_direct_pct:.1f}% Clean_no1.5B={clean_direct_pct:.1f}% Tot_no1.5B={overall_ane_pct:.1f}%")
    if tau_direct > 1e8:
        print(f"                 cats: {cat_s}")
    return sp_rec, clean_fp, cas_f1, overall_ane_pct


def calibrate_v3(ev_cal: dict):
    """Calibrate two-sided Conformal Cascade thresholds strictly on calib.bin."""
    y = ev_cal["has_pii"]
    p_scores = np.sort(ev_cal["max_any"][y == 1])
    n_p = len(p_scores)
    taus_clean = {
        "ultra": round(float(p_scores[0] - 0.10), 4),
        "strict": round(float(p_scores[max(0, int(0.0018 * n_p))]), 4),
        "fast": round(float(p_scores[max(0, int(0.0050 * n_p))]), 4),
    }
    # Calibrate direct-PII margin thresholds on flagged calib docs so direct-accepted docs have >=99.8% (strict) / >=99.5% (fast) exact span F1!
    taus_direct = {"ultra": 999.0}
    for mode, target_f1 in [("strict", 99.75), ("fast", 99.45)]:
        tc = taus_clean[mode]
        fl = ev_cal["max_any"] >= tc
        best_m = 999.0
        for m in np.linspace(1.0, 14.0, 131):
            dp = fl & (ev_cal["min_margin"] >= m)
            if dp.sum() < 50:
                continue
            tp = int(ev_cal["tp"][dp].sum())
            fp = int(ev_cal["fp"][dp].sum())
            fn = int(ev_cal["fn"][dp].sum())
            f1 = 200.0 * tp / max(2 * tp + fp + fn, 1)
            if f1 >= target_f1:
                best_m = round(float(m), 3)
                break
        taus_direct[mode] = best_m
    return taus_clean, taus_direct


class StaticV3Wrap(nn.Module):
    def __init__(self, core: nn.Module, B: int):
        super().__init__()
        self.core = core
        self.B = B

    def forward(self, x, e_mem, vmask, amask):
        return self.core(x, e_mem, vmask, amask, self.B)


def export_v3(model: ScreenerV3TrainModel, emb_f32: np.ndarray, ortho_f32: np.ndarray,
              canon_id: np.ndarray, taus_clean: dict, taus_direct: dict,
              pk_cal: dict, out_prefix: str = "model/v3"):
    os.makedirs("train/checkpoints", exist_ok=True)
    os.makedirs(out_prefix, exist_ok=True)
    # 1. Folded [200064, 256] FP16 embedding table (proj + ortho_mlp -> 0 runtime cost!)
    emb_f16 = model.fold_embedding_f16(emb_f32, ortho_f32)
    emb_path = os.path.join(out_prefix, "pf_screener_emb.f16")
    emb_f16.tofile(emb_path)
    print(f"Wrote {emb_path} ({emb_f16.shape}, {emb_f16.nbytes / 1e6:.1f} MB)")

    # 2. Tokenizer Compression canonical IDs [200064] uint32
    canon_path = os.path.join(out_prefix, "pf_screener_canon.u32")
    canon_id.astype(np.uint32).tofile(canon_path)
    print(f"Wrote {canon_path} ({canon_id.nbytes / 1e3:.1f} KB)")

    # 3. Quantized INT8 + FP16-scale Engram table: packed row-by-row [scale_f16 (2B), q_i8 (64B)] = 66B * 2^20 = 69.2 MB
    q_i8, sc_f16 = model.quantize_engram_int8()
    engram_path = os.path.join(out_prefix, "pf_screener_engram.q8")
    row_dt = np.dtype([("scale", "<f2"), ("q", "i1", (D_MEM,))])
    packed_eng = np.empty(ENGRAM_SLOTS, dtype=row_dt)
    packed_eng["scale"] = sc_f16
    packed_eng["q"] = q_i8
    packed_eng.tofile(engram_path)
    print(f"Wrote {engram_path} ({ENGRAM_SLOTS} x {D_MEM} int8+f16, {packed_eng.nbytes / 1e6:.1f} MB)")

    # 4. CoreML FP16 models for B=1 and B=16 + W8A8 B=16 candidate
    core_cpu = model.core.cpu().eval()
    for B in (1, 16):
        wrap = StaticV3Wrap(core_cpu, B).eval()
        x_d = torch.randn(B, C_DIM, 1, W_WIN)
        e_d = torch.randn(B, D_MEM, 1, W_WIN)
        vm_d = torch.ones(B, 1, 1, W_WIN)
        am_d = torch.zeros(B, 1, W_WIN, W_WIN)
        with torch.no_grad():
            tr = torch.jit.trace(wrap, (x_d, e_d, vm_d, am_d))
        mlm = ct.convert(
            tr,
            convert_to="mlprogram",
            compute_precision=ct.precision.FLOAT16,
            minimum_deployment_target=ct.target.macOS15,
            inputs=[
                ct.TensorType(name="x", shape=(B, C_DIM, 1, W_WIN), dtype=np.float16),
                ct.TensorType(name="e_mem", shape=(B, D_MEM, 1, W_WIN), dtype=np.float16),
                ct.TensorType(name="vmask", shape=(B, 1, 1, W_WIN), dtype=np.float16),
                ct.TensorType(name="amask", shape=(B, 1, W_WIN, W_WIN), dtype=np.float16),
            ],
            outputs=[ct.TensorType(name="logits", dtype=np.float16)],
        )
        pkg = f"train/checkpoints/pf_screener_v3_b{B}.mlpackage"
        mlm.save(pkg)
        mc_src = f"train/checkpoints/pf_screener_v3_b{B}.mlmodelc"
        mc_dst = os.path.join(out_prefix, f"pf_screener_b{B}.mlmodelc")
        subprocess.run(["rm", "-rf", mc_src, mc_dst], check=True)
        subprocess.run([COREMLC, "compile", pkg, "train/checkpoints"], check=True)
        subprocess.run(["mv", mc_src, mc_dst], check=True)
        print(f"Compiled {mc_dst}")

        # Also export W8A8 B=16 candidate into train/checkpoints/v3_w8a8 for parity + speed testing!
        if B == 16:
            try:
                w_cfg = cto.OptimizationConfig(global_config=cto.OpLinearQuantizerConfig(mode="linear_symmetric", dtype="int8"))
                mlm_w8 = cto.linear_quantize_weights(mlm, config=w_cfg)
                a_cfg = cto.OptimizationConfig(global_config=cto.experimental.OpActivationLinearQuantizerConfig(mode="linear_symmetric"))
                samples = []
                w_eng = (q_i8.astype(np.float32) * sc_f16[:, None].astype(np.float32))
                for s0 in range(0, min(len(pk_cal["ids"]), 16 * 8), 16):
                    if s0 + 16 > len(pk_cal["ids"]):
                        break
                    ids_b = pk_cal["ids"][s0:s0 + 16]
                    seg_b = pk_cal["seg"][s0:s0 + 16]
                    vm_b = pk_cal["vmask"][s0:s0 + 16]
                    h_b = compute_engram_hashes_np(ids_b, seg_b, canon_id)
                    em_b = (w_eng[h_b].sum(axis=1) * (1.0 / math.sqrt(6.0))).transpose(0, 2, 1)[:, :, None, :]
                    em_b = (em_b * vm_b[:, None, None, :]).astype(np.float16)
                    x_b = emb_f16[ids_b].transpose(0, 2, 1)[:, :, None, :].copy()
                    am_b = build_amask_batch(torch.from_numpy(seg_b)).numpy().astype(np.float16)
                    samples.append({"x": x_b, "e_mem": em_b, "vmask": vm_b.astype(np.float16)[:, None, None, :], "amask": am_b})
                mlm_q = cto.experimental.linear_quantize_activations(mlm_w8, a_cfg, sample_data=samples)
                qdir = "train/checkpoints/v3_w8a8"
                os.makedirs(qdir, exist_ok=True)
                pkg_q = os.path.join(qdir, "pf_screener_v3_w8a8_b16.mlpackage")
                mlm_q.save(pkg_q)
                subprocess.run([COREMLC, "compile", pkg_q, qdir], check=True)
                print(f"Compiled W8A8 candidate: {qdir}/pf_screener_v3_w8a8_b16.mlmodelc")
            except Exception as e:
                print(f"W8A8 export note: {e}")

    meta = {
        "version": 3,
        "arch": "engram_factor_cca_3l_33cls",
        "vocab": VOCAB,
        "c_dim": C_DIM,
        "ff_dim": FF_DIM,
        "d_mem": D_MEM,
        "engram_slots": ENGRAM_SLOTS,
        "engram_heads": 6,
        "w_win": W_WIN,
        "gap_tok": GAP_TOK,
        "n_out": N_OUT,
        "thresholds_logit": taus_clean,
        "thresholds_direct_margin": taus_direct,
    }
    meta_path = os.path.join(out_prefix, "pf_screener.json")
    with open(meta_path, "w") as f:
        json.dump(meta, f, indent=2)
    print(f"Wrote {meta_path}: {meta}")


def main():
    torch.manual_seed(42)
    np.random.seed(42)
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    print(f"Training v3 Engram-33 Conformal Cascade on device: {device}")

    canon_id, ortho_f32, n_canon = build_vocab_tables("model/o200k_base.tiktoken")
    print(f"Tokenizer compression: {VOCAB} -> {n_canon} canonical IDs ({100.0*(1.0 - n_canon/VOCAB):.1f}% reduction) + 24-d ortho prior")

    emb_f32 = load_teacher_embedding("model/model.safetensors")
    model = ScreenerV3TrainModel(emb_f32, ortho_f32, C_DIM, FF_DIM, D_MEM, N_OUT).to(device)
    n_bb = sum(p.numel() for n, p in model.named_parameters() if "engram" not in n)
    n_eng = model.engram.weight.numel()
    print(f"Screener v3 params: backbone={n_bb:,} + Engram={n_eng:,} (total={n_bb + n_eng:,})")

    # Load all 45.4M teacher-labeled tokens (identical frozen calib/test splits to v1 & v2!)
    docs_tr = (
        load_teacher_bin("train/data/train_r1.bin") +
        load_teacher_bin("train/data/train_v2a.bin") +
        load_teacher_bin("train/data/train_v2b.bin")
    )
    docs_mine = load_teacher_bin("train/data/mine_pool.bin")
    docs_cal = load_teacher_bin("train/data/calib.bin")
    docs_tst = load_teacher_bin("train/data/test.bin")

    pk_tr = pack_windows(docs_tr)
    pk_mine = pack_windows(docs_mine)
    pk_cal = pack_windows(docs_cal)
    pk_tst = pack_windows(docs_tst)
    print(f"Packed windows: train={pk_tr['ids'].shape[0]:,}, mine={pk_mine['ids'].shape[0]:,}, "
          f"cal={pk_cal['ids'].shape[0]:,}, test={pk_tst['ids'].shape[0]:,}")

    # Round 1: 5 epochs over 39.5M train tokens with separate Engram LR/WD
    epochs_r1 = 5
    bs = 128
    steps_r1 = epochs_r1 * (pk_tr["ids"].shape[0] // bs)
    bb_params = [p for n, p in model.named_parameters() if "engram" not in n]
    eng_params = [model.engram.weight]
    opt = torch.optim.AdamW([
        {"params": bb_params, "lr": 2.2e-3, "weight_decay": 1e-2},
        {"params": eng_params, "lr": 1.5e-3, "weight_decay": 2e-2},
    ])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps_r1, eta_min=5e-5)

    print(f"\n=== Round 1: 33-Class Engram Distillation ({epochs_r1} epochs) ===")
    best_cal_score = -1e9
    best_state = None
    for ep in range(1, epochs_r1 + 1):
        train_epoch(model, pk_tr, canon_id, opt, sched, device, batch_size=bs, tag=f"V3-R1 ep {ep}/{epochs_r1}")
        ev_cal = eval_v3_full(model, pk_cal, docs_cal, canon_id, device)
        tc, td = calibrate_v3(ev_cal)
        sp_r, cfp, cf1, tot_ane = summarize_v3(f"CAL-R1e{ep}", ev_cal, tc["strict"], td["strict"])
        # Score rewards high ANE direct+skip coverage AND low clean FP AND high F1
        score = tot_ane - 0.5 * cfp + 2.0 * (cf1 - 99.0)
        if score > best_cal_score:
            best_cal_score = score
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            print(f"    -> New best calib checkpoint (score={score:.2f}, strict thr={tc['strict']:+.3f}, mrg>={td['strict']:.2f})")

    model.load_state_dict({k: v.to(device) for k, v in best_state.items()})

    # Round 2: Hard-Example Mining on Unseen mine_pool (both hard clean FPs AND hard 33-class span errors!)
    print("\n=== Round 2: Hard-Example Mining on Unseen mine_pool (2 epochs) ===")
    ev_m = eval_v3_full(model, pk_mine, docs_mine, canon_id, device)
    hard_pii_docs = set(np.where((ev_m["has_pii"] == 1) & ((ev_m["exact_match"] == 0) | (ev_m["max_any"] < -1.0)))[0].tolist())
    hard_clean_docs = set(np.where((ev_m["has_pii"] == 0) & (ev_m["max_any"] > -3.0))[0].tolist())
    print(f"Mined from {len(docs_mine)} unseen docs: {len(hard_pii_docs)} hard PII/span-err docs, {len(hard_clean_docs)} hard clean FP docs")

    docs_r2 = docs_tr + docs_mine
    pk_r2 = pack_windows(docs_r2)
    off = len(docs_tr)
    hard_win = set()
    for w_i, _, _, d_i in pk_r2["segs"]:
        if d_i >= off:
            md = d_i - off
            if md in hard_pii_docs or md in hard_clean_docs:
                hard_win.add(w_i)
    base_idx = np.arange(pk_r2["ids"].shape[0], dtype=np.int64)
    hard_arr = np.array(sorted(hard_win), dtype=np.int64)
    r2_idx = np.concatenate([base_idx, hard_arr, hard_arr])
    print(f"Round 2 effective windows: {len(r2_idx):,} (base {len(base_idx):,})")

    epochs_r2 = 2
    steps_r2 = epochs_r2 * (len(r2_idx) // bs)
    opt2 = torch.optim.AdamW([
        {"params": bb_params, "lr": 4.0e-4, "weight_decay": 1e-2},
        {"params": eng_params, "lr": 3.0e-4, "weight_decay": 2e-2},
    ])
    sched2 = torch.optim.lr_scheduler.CosineAnnealingLR(opt2, T_max=steps_r2, eta_min=1e-5)

    for ep in range(1, epochs_r2 + 1):
        train_epoch(model, pk_r2, canon_id, opt2, sched2, device, batch_size=bs, tag=f"V3-R2 ep {ep}/{epochs_r2}", sample_idx=r2_idx)
        ev_cal = eval_v3_full(model, pk_cal, docs_cal, canon_id, device)
        tc, td = calibrate_v3(ev_cal)
        sp_r, cfp, cf1, tot_ane = summarize_v3(f"CAL-R2e{ep}", ev_cal, tc["strict"], td["strict"])
        score = tot_ane - 0.5 * cfp + 2.0 * (cf1 - 99.0)
        if score >= best_cal_score:
            best_cal_score = score
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            print(f"    -> New best calib checkpoint (score={score:.2f})")

    model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    os.makedirs("train/checkpoints", exist_ok=True)
    torch.save(model.state_dict(), "train/checkpoints/screener_v3_final.pt")

    # Final Calibration on calib.bin + Evaluation on frozen unseen test.bin (FP32 Engram vs INT8 Engram!)
    print("\n=== Final Conformal Cascade Calibration on calib.bin ===")
    ev_cal = eval_v3_full(model, pk_cal, docs_cal, canon_id, device)
    tc, td = calibrate_v3(ev_cal)
    print(f"Calibrated clean-skip thresholds: {tc}")
    print(f"Calibrated direct-PII margin thresholds: {td}")
    for m in ("ultra", "strict", "fast"):
        summarize_v3(f"CAL:{m}", ev_cal, tc[m], td[m])

    print("\n=== Final Unseen Test Evaluation (test.bin — FP32 Engram) ===")
    ev_tst = eval_v3_full(model, pk_tst, docs_tst, canon_id, device)
    for m in ("ultra", "strict", "fast"):
        summarize_v3(f"TST:{m}", ev_tst, tc[m], td[m])
    print("Clean-skip-only sweep on test.bin (apples-to-apples vs v1 & v2):")
    for thr in (-6.0, -4.5, -3.5, -2.5, -2.0, -1.0, 0.0):
        summarize_v3(f"T@{thr:+.1f}", ev_tst, thr, 1e9)
    print("Direct-PII margin sweep on test.bin (at strict clean-skip):")
    for mrg in (2.0, 3.0, 4.0, 5.0, 6.0, 8.0, 10.0):
        summarize_v3(f"M@{mrg:4.1f}", ev_tst, tc["strict"], mrg)

    # Verify INT8 Engram quantization parity on test.bin BEFORE exporting!
    print("\n=== Verifying INT8 Engram Quantization Parity on test.bin ===")
    q_i8, sc_f16 = model.quantize_engram_int8()
    w_deq = (q_i8.astype(np.float32) * sc_f16[:, None].astype(np.float32))
    orig_w = model.engram.weight.data.clone()
    model.engram.weight.data.copy_(torch.from_numpy(w_deq).to(device))
    ev_q8 = eval_v3_full(model, pk_tst, docs_tst, canon_id, device)
    for m in ("strict", "fast"):
        summarize_v3(f"Q8:{m}", ev_q8, tc[m], td[m])
    model.engram.weight.data.copy_(orig_w)

    print("\n=== Exporting v3 Engram-33 CoreML + Folded Emb + INT8 Engram ===")
    export_v3(model, emb_f32, ortho_f32, canon_id, tc, td, pk_cal, out_prefix="model/v3")


if __name__ == "__main__":
    main()
