#!/usr/bin/env python3
"""Train Screener v3.5: Fast Combined-Round Warm-Start (~5 min!) with:
  1. ArtDistill Counterfactual Hard-Boundary Shard (24k teacher-verified counterfactual docs)
  2. Active Easy-Window Pruning (keeps 100% ArtDistill + 100% hard/uncertain windows + 20% anchor replay -> 3x faster!)
  3. Decoupled Type-2 Feeling-of-Knowing (FoK) 34th Channel trained strictly on unseen mine_pool.bin (zero desync!)
"""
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

from screener_v2 import load_teacher_embedding, W_WIN
from screener_v3 import (
    VOCAB, C_DIM, FF_DIM, D_MEM, ENGRAM_SLOTS,
    build_vocab_tables, compute_engram_hashes_np,
)
from screener_v35 import ScreenerV35TrainModel, N_OUT_V35
from train_screener import load_teacher_bin, pack_windows, build_amask_batch, COREMLC, CATS, GAP_TOK
from train_screener_v3 import batch_loss_v3, viterbi_bioes_np, extract_spans


def fok_loss_fn(out34: torch.Tensor, tags: torch.Tensor, vm: torch.Tensor) -> torch.Tensor:
    """Supervise 34th Decoupled FoK channel against exact Type-1 token disagreement (asymmetric PII weighting)."""
    lg33 = out34[:, :33, 0, :].detach()
    fok = out34[:, 33, 0, :]  # [B, W]
    pred = lg33.argmax(dim=1)
    is_err = (pred != tags).float()
    # Asymmetric System-1 decision utility weights: missed PII error costs 4x, spurious PII costs 2x
    w = torch.ones_like(is_err)
    w = w + 3.0 * ((tags > 0) & (pred != tags)).float()
    w = w + 1.0 * ((tags == 0) & (pred > 0)).float()
    bce = F.binary_cross_entropy_with_logits(fok, is_err, reduction="none")
    return (bce * w * vm).sum() / vm.sum().clamp_min(1.0)


@torch.no_grad()
def select_hard_windows(model, packed, canon_id, device, batch_size=256):
    """Fast 15s pass to identify hard/uncertain windows (ArtRL-style active easy-window pruning!)."""
    model.eval()
    N = packed["ids"].shape[0]
    is_hard = np.zeros(N, dtype=bool)
    for i0 in range(0, N, batch_size):
        i1 = min(i0 + batch_size, N)
        ids_np = packed["ids"][i0:i1]
        seg_np = packed["seg"][i0:i1]
        h_np = compute_engram_hashes_np(ids_np, seg_np, canon_id)
        ids = torch.from_numpy(ids_np).long().to(device)
        h_idx = torch.from_numpy(h_np).long().to(device)
        vm = torch.from_numpy(packed["vmask"][i0:i1]).to(device)
        am = build_amask_batch(torch.from_numpy(seg_np).to(device))
        tags = torch.from_numpy(packed["tags"][i0:i1]).long().to(device)

        lg33 = model(ids, h_idx, vm.unsqueeze(1).unsqueeze(2), am)[:, :33, 0, :]
        pred = lg33.argmax(dim=1)
        has_err = ((pred != tags) & (vm > 0.5)).any(dim=1)
        lg_any = (torch.logsumexp(lg33[:, 1:, :], dim=1) - lg33[:, 0, :]).masked_fill(vm < 0.5, -30.0)
        top2 = torch.topk(lg33, 2, dim=1).values
        min_mrg = (top2[:, 0, :] - top2[:, 1, :]).masked_fill(vm < 0.5, 30.0).min(dim=1).values
        # Keep window if ANY error OR borderline clean logit > -4.5 OR low margin < 3.5
        hard = has_err | ((tags.max(dim=1).values == 0) & (lg_any.max(dim=1).values > -4.5)) | (min_mrg < 3.5)
        is_hard[i0:i1] = hard.cpu().numpy()
    return np.where(is_hard)[0]


def train_stage1_epoch(model, packed, canon_id, opt, sched, device, sample_idx, batch_size=128, tag=""):
    model.train()
    perm = sample_idx[np.random.permutation(len(sample_idx))]
    t0 = time.time()
    tot_l = 0.0
    n_st = 0
    for i0 in range(0, len(perm), batch_size):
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
        am = build_amask_batch(torch.from_numpy(seg_np).to(device))

        opt.zero_grad(set_to_none=True)
        out34 = model(ids, h_idx, vm.unsqueeze(1).unsqueeze(2), am)
        loss = batch_loss_v3(out34[:, :33], tags, pr, vm) + 0.5 * fok_loss_fn(out34, tags, vm)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if sched is not None:
            sched.step()
        tot_l += float(loss.item())
        n_st += 1
    dt = time.time() - t0
    print(f"  [{tag}] loss={tot_l / max(n_st, 1):.4f} lr={opt.param_groups[0]['lr']:.2e} "
          f"time={dt:.1f}s ({len(perm) * W_WIN / max(dt, 1e-3) / 1e3:.0f}k tok/s)")


def train_fok_only_epoch(model, packed, canon_id, opt, device, batch_size=128, tag=""):
    """Stage 2: Type-1 frozen in eval() mode; train ONLY Decoupled Type-2 FoK head on unseen mine_pool!"""
    model.eval()
    model.core.fok_head.train()
    N = packed["ids"].shape[0]
    perm = np.random.permutation(N)
    t0 = time.time()
    tot_l = 0.0
    n_st = 0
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
        vm = torch.from_numpy(packed["vmask"][idx]).to(device)
        am = build_amask_batch(torch.from_numpy(seg_np).to(device))

        opt.zero_grad(set_to_none=True)
        out34 = model(ids, h_idx, vm.unsqueeze(1).unsqueeze(2), am)
        loss = fok_loss_fn(out34, tags, vm)
        loss.backward()
        opt.step()
        tot_l += float(loss.item())
        n_st += 1
    dt = time.time() - t0
    print(f"  [{tag}] fok_loss={tot_l / max(n_st, 1):.5f} time={dt:.1f}s")


@torch.no_grad()
def eval_v35_full(model, packed, docs, canon_id, device, batch_size=128):
    model.eval()
    N = packed["ids"].shape[0]
    ndoc = packed["ndoc"]
    doc_max_any = np.full(ndoc, -1e9, dtype=np.float32)
    doc_min_mrg = np.full(ndoc, 1e9, dtype=np.float32)
    doc_fok_max = np.full(ndoc, -1e9, dtype=np.float32)
    doc_fok_sum = np.zeros(ndoc, dtype=np.float32)
    doc_lp = [np.zeros((len(docs[d][0]), 33), dtype=np.float32) for d in range(ndoc)]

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

        out34 = model(ids, h_idx, vm.unsqueeze(1).unsqueeze(2), am)[:, :, 0, :]
        lg33 = out34[:, :33, :]
        fok = out34[:, 33, :]
        lp = F.log_softmax(lg33, dim=1)
        lg_any = torch.logsumexp(lg33[:, 1:, :], dim=1) - lg33[:, 0, :]
        top2 = torch.topk(lg33, 2, dim=1).values
        mrg = top2[:, 0, :] - top2[:, 1, :]
        fok_p = torch.sigmoid(fok)

        lp_np = lp.transpose(1, 2).cpu().numpy()
        any_np = lg_any.cpu().numpy()
        mrg_np = mrg.cpu().numpy()
        fm_np = fok.cpu().numpy()
        fp_np = fok_p.cpu().numpy()

        for bi, w_i in enumerate(range(i0, i1)):
            for st, en, d_i, off in win_to_segs[w_i]:
                L = en - st
                T_doc = doc_lp[d_i].shape[0]
                skip = 0 if off == 0 else min(16, L // 4)
                p0 = off + skip
                take = min(L - skip, T_doc - p0)
                if take > 0:
                    doc_lp[d_i][p0:p0 + take] = lp_np[bi, st + skip:st + skip + take]
                    doc_fok_sum[d_i] += float(fp_np[bi, st + skip:st + skip + take].sum())
                m_any = float(any_np[bi, st:en].max())
                if m_any > doc_max_any[d_i]: doc_max_any[d_i] = m_any
                m_mrg = float(mrg_np[bi, st:en].min())
                if m_mrg < doc_min_mrg[d_i]: doc_min_mrg[d_i] = m_mrg
                m_fok = float(fm_np[bi, st:en].max())
                if m_fok > doc_fok_max[d_i]: doc_fok_max[d_i] = m_fok

    has_pii = np.zeros(ndoc, dtype=np.int32)
    nspans = np.zeros(ndoc, dtype=np.int32)
    tp = np.zeros(ndoc, dtype=np.int32)
    fp = np.zeros(ndoc, dtype=np.int32)
    fn = np.zeros(ndoc, dtype=np.int32)
    cat_tp = np.zeros(8, dtype=np.int64); cat_fp = np.zeros(8, dtype=np.int64); cat_fn = np.zeros(8, dtype=np.int64)
    for d in range(ndoc):
        _, tg_ref, _ = docs[d]
        if tg_ref.size == 0:
            continue
        sp_r = extract_spans(tg_ref)
        sp_p = extract_spans(viterbi_bioes_np(doc_lp[d]))
        if sp_r:
            has_pii[d] = 1
            nspans[d] = len(sp_r)
        tp[d] = len(sp_r & sp_p)
        fp[d] = len(sp_p - sp_r)
        fn[d] = len(sp_r - sp_p)
        for s in sp_r & sp_p: cat_tp[s[2]] += 1
        for s in sp_p - sp_r: cat_fp[s[2]] += 1
        for s in sp_r - sp_p: cat_fn[s[2]] += 1

    return {
        "max_any": doc_max_any,
        "min_mrg": doc_min_mrg,
        "fok_max": doc_fok_max,
        "fok_sum": doc_fok_sum,
        "has_pii": has_pii, "nspans": nspans, "tp": tp, "fp": fp, "fn": fn,
        "cat_tp": cat_tp, "cat_fp": cat_fp, "cat_fn": cat_fn,
    }


def eval_cascade_mode(label, cal, tst, q_clean, score_name, target_direct_f1):
    # Clean-skip threshold on calib
    p_scores = np.sort(cal["max_any"][cal["has_pii"] == 1])
    tc = float(p_scores[max(0, int(q_clean * len(p_scores)))])

    # Lower score = MORE confident -> accept direct ANE 33-class!
    def get_sc(ev):
        if score_name == "min_mrg": return -ev["min_mrg"]
        if score_name == "fok_max": return ev["fok_max"]
        return ev["fok_sum"]

    sc_c = get_sc(cal)
    fl_c = cal["max_any"] >= tc
    vals = np.unique(np.quantile(sc_c[fl_c], np.linspace(0.01, 0.99, 250)))
    best_thr = -1e18
    for v in vals:
        dp = fl_c & (sc_c <= v)
        if dp.sum() < 50: continue
        tp, fp, fn = int(cal["tp"][dp].sum()), int(cal["fp"][dp].sum()), int(cal["fn"][dp].sum())
        f1 = 200.0 * tp / max(2 * tp + fp + fn, 1)
        if f1 >= target_direct_f1:
            best_thr = float(v)

    # Test evaluation
    pm = tst["has_pii"] == 1
    cm = tst["has_pii"] == 0
    fl_t = tst["max_any"] >= tc
    dp_t = fl_t & (get_sc(tst) <= best_thr)
    def_t = fl_t & (~dp_t)
    tot_sp = int(tst["nspans"][pm].sum())
    scr_fn = int(tst["nspans"][pm & (~fl_t)].sum())
    cas_fn = scr_fn + int(tst["fn"][dp_t].sum())
    cas_fp = int(tst["fp"][dp_t].sum())
    cas_tp = tot_sp - cas_fn
    cas_f1 = 200.0 * cas_tp / max(2 * cas_tp + cas_fp + cas_fn, 1)
    cas_r = 100.0 * cas_tp / max(tot_sp, 1)
    clean_fp = 100.0 * fl_t[cm].mean()
    pii_dir = 100.0 * dp_t[pm].mean()
    clean_ane = 100.0 * (~def_t[cm]).mean()
    tot_ane = 100.0 * (~def_t).mean()
    print(f"  [{label:14s} {score_name:7s}] tc={tc:+.3f} dt={best_thr:+.4f} | cleanFP={clean_fp:5.2f}% | "
          f"TEST F1={cas_f1:.3f}% R={cas_r:.3f}% (FN={cas_fn:3d} FP={cas_fp:3d}) | "
          f"PII_direct={pii_dir:5.1f}% Clean_ANE={clean_ane:5.1f}% Tot_ANE={tot_ane:5.1f}%")
    return tc, best_thr, pii_dir, tot_ane


class StaticV35Wrap(nn.Module):
    def __init__(self, core: nn.Module, B: int):
        super().__init__()
        self.core = core
        self.B = B

    def forward(self, x, e_mem, vmask, amask):
        return self.core(x, e_mem, vmask, amask, self.B)


def export_v35(model, emb_f32, ortho_f32, canon_id, taus_clean, taus_fok, taus_mrg, out_prefix="model/v35"):
    os.makedirs(out_prefix, exist_ok=True)
    emb_f16 = model.fold_embedding_f16(emb_f32, ortho_f32)
    emb_f16.tofile(os.path.join(out_prefix, "pf_screener_emb.f16"))
    canon_id.astype(np.uint32).tofile(os.path.join(out_prefix, "pf_screener_canon.u32"))

    q_i8, sc_f16 = model.quantize_engram_int8()
    row_dt = np.dtype([("scale", "<f2"), ("q", "i1", (D_MEM,))])
    packed_eng = np.empty(ENGRAM_SLOTS, dtype=row_dt)
    packed_eng["scale"] = sc_f16
    packed_eng["q"] = q_i8
    packed_eng.tofile(os.path.join(out_prefix, "pf_screener_engram.q8"))

    core_cpu = model.core.cpu().eval()
    for B in (1, 16):
        wrap = StaticV35Wrap(core_cpu, B).eval()
        with torch.no_grad():
            tr = torch.jit.trace(wrap, (
                torch.randn(B, C_DIM, 1, W_WIN),
                torch.randn(B, D_MEM, 1, W_WIN),
                torch.ones(B, 1, 1, W_WIN),
                torch.zeros(B, 1, W_WIN, W_WIN),
            ))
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
        pkg = f"train/checkpoints/pf_screener_v35_b{B}.mlpackage"
        mlm.save(pkg)
        mc_src = f"train/checkpoints/pf_screener_v35_b{B}.mlmodelc"
        mc_dst = os.path.join(out_prefix, f"pf_screener_b{B}.mlmodelc")
        subprocess.run(["rm", "-rf", mc_src, mc_dst], check=True)
        subprocess.run([COREMLC, "compile", pkg, "train/checkpoints"], check=True)
        subprocess.run(["mv", mc_src, mc_dst], check=True)
        print(f"Compiled {mc_dst}")

    meta = {
        "version": 35,
        "arch": "engram_factor_cca_3l_33cls_fok",
        "vocab": VOCAB,
        "c_dim": C_DIM,
        "ff_dim": FF_DIM,
        "d_mem": D_MEM,
        "engram_slots": ENGRAM_SLOTS,
        "engram_heads": 6,
        "w_win": W_WIN,
        "gap_tok": GAP_TOK,
        "n_out": N_OUT_V35,
        "thresholds_logit": taus_clean,
        "thresholds_direct_margin": taus_mrg,
        "thresholds_fok_max": taus_fok,
    }
    with open(os.path.join(out_prefix, "pf_screener.json"), "w") as f:
        json.dump(meta, f, indent=2)
    print(f"Wrote {out_prefix}/pf_screener.json: {meta}")


def main():
    torch.manual_seed(42)
    np.random.seed(42)
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    t_all = time.time()

    canon_id, ortho_f32, _ = build_vocab_tables("model/o200k_base.tiktoken")
    emb_f32 = load_teacher_embedding("model/model.safetensors")
    model = ScreenerV35TrainModel(emb_f32, ortho_f32, C_DIM, FF_DIM, D_MEM).to(device)
    model.load_v3_warmstart("train/checkpoints/screener_v3_final.pt", device)

    docs_base = (
        load_teacher_bin("train/data/train_r1.bin") +
        load_teacher_bin("train/data/train_v2a.bin") +
        load_teacher_bin("train/data/train_v2b.bin")
    )
    docs_art = load_teacher_bin("train/data/artdistill_v35.bin")
    docs_mine = load_teacher_bin("train/data/mine_pool.bin")
    docs_cal = load_teacher_bin("train/data/calib.bin")
    docs_tst = load_teacher_bin("train/data/test.bin")

    pk_base = pack_windows(docs_base)
    pk_art = pack_windows(docs_art)
    pk_mine = pack_windows(docs_mine)
    pk_cal = pack_windows(docs_cal)
    pk_tst = pack_windows(docs_tst)

    # Active Easy-Window Pruning: keep 100% hard windows + 20% easy anchor replay + 3x ArtDistill!
    print("\n=== Active Easy-Window Pruning on Base Train Corpus ===")
    hard_base = select_hard_windows(model, pk_base, canon_id, device)
    all_base = np.arange(pk_base["ids"].shape[0], dtype=np.int64)
    easy_mask = np.ones(len(all_base), dtype=bool)
    easy_mask[hard_base] = False
    easy_idx = all_base[easy_mask]
    replay_idx = np.random.choice(easy_idx, size=max(1, len(easy_idx) // 5), replace=False)

    # Concatenate pruned base + ArtDistill into one packed dict
    docs_s1 = docs_base + docs_art
    pk_s1 = {
        k: np.concatenate([pk_base[k], pk_art[k]], axis=0)
        for k in ("ids", "vmask", "seg", "tags", "probs")
    }
    off_art = pk_base["ids"].shape[0]
    art_idx = np.arange(off_art, off_art + pk_art["ids"].shape[0], dtype=np.int64)
    s1_idx = np.concatenate([hard_base, replay_idx, art_idx, art_idx, art_idx])
    print(f"Pruned Stage-1 windows: {len(s1_idx):,} (hard={len(hard_base):,}, 20%-replay={len(replay_idx):,}, 3x-ArtDistill={3*len(art_idx):,}) vs {len(all_base):,} full!")

    # Stage 1: 2 Fast Pruned Epochs (Type-1 gentle fine-tune + Type-2 FoK warmup)
    bs = 128
    ep_s1 = 2
    steps_s1 = ep_s1 * (len(s1_idx) // bs)
    bb_p = [p for n, p in model.named_parameters() if "engram" not in n and "fok_head" not in n]
    eng_p = [model.engram.weight]
    fok_p = list(model.core.fok_head.parameters())
    opt1 = torch.optim.AdamW([
        {"params": bb_p,  "lr": 3.5e-4, "weight_decay": 1e-2},
        {"params": eng_p, "lr": 3.0e-4, "weight_decay": 2e-2},
        {"params": fok_p, "lr": 2.0e-3, "weight_decay": 1e-2},
    ])
    sched1 = torch.optim.lr_scheduler.CosineAnnealingLR(opt1, T_max=steps_s1, eta_min=2e-5)

    print(f"\n=== Stage 1: Warm-Start ArtDistill Fine-Tune ({ep_s1} pruned epochs) ===")
    for ep in range(1, ep_s1 + 1):
        train_stage1_epoch(model, pk_s1, canon_id, opt1, sched1, device, s1_idx, batch_size=bs, tag=f"V35-S1 ep {ep}/{ep_s1}")

    # Stage 2: Freeze Type-1 completely; train ONLY Decoupled Type-2 FoK head on STRICTLY UNSEEN mine_pool!
    print("\n=== Stage 2: Decoupled Type-2 FoK Training on Strictly Unseen mine_pool (6 fast epochs) ===")
    for n, p in model.named_parameters():
        p.requires_grad = ("fok_head" in n)
    opt2 = torch.optim.AdamW(fok_p, lr=1.5e-3, weight_decay=1e-2)
    for ep in range(1, 7):
        train_fok_only_epoch(model, pk_mine, canon_id, opt2, device, batch_size=bs, tag=f"V35-FoK ep {ep}/6")

    sd_save = {k: v.half() if k == "engram.weight" else v
               for k, v in model.state_dict().items()
               if k not in ("emb_frozen", "ortho_frozen")}
    torch.save(sd_save, "train/checkpoints/screener_v35_final.pt")

    # Final Evaluation on strictly held-out calib.bin -> test.bin
    print("\n=== Evaluating v3.5 (ArtDistill + Decoupled Type-2 FoK) on Frozen Unseen test.bin ===")
    ev_cal = eval_v35_full(model, pk_cal, docs_cal, canon_id, device)
    ev_tst = eval_v35_full(model, pk_tst, docs_tst, canon_id, device)

    tp_a, fp_a, fn_a = int(ev_tst["tp"].sum()), int(ev_tst["fp"].sum()), int(ev_tst["fn"].sum())
    print(f"Standalone v3.5 ANE33 Exact-Span F1: {200.0*tp_a/max(2*tp_a+fp_a+fn_a,1):.2f}% (was v3: 88.91%)")
    for k in range(8):
        p = ev_tst["cat_tp"][k] / max(ev_tst["cat_tp"][k] + ev_tst["cat_fp"][k], 1)
        r = ev_tst["cat_tp"][k] / max(ev_tst["cat_tp"][k] + ev_tst["cat_fn"][k], 1)
        f1 = 200.0 * p * r / max(p + r, 1e-9)
        print(f"  {CATS[k]:16s}: F1={f1:6.2f}% (P={100*p:6.2f}% R={100*r:6.2f}%)")

    taus_clean, taus_fok, taus_mrg = {}, {}, {}
    p_scores = np.sort(ev_cal["max_any"][ev_cal["has_pii"] == 1])
    taus_clean["ultra"] = round(float(p_scores[0] - 0.10), 4)
    taus_fok["ultra"] = -999.0
    taus_mrg["ultra"] = 999.0

    for mode, qc, tf1 in [("strict", 0.0018, 99.75), ("fast", 0.0050, 99.45), ("turbo", 0.0050, 99.00)]:
        print(f"\n--- Mode: {mode.upper()} (target_direct_F1={tf1:.2f}%) ---")
        tc, dm, _, _ = eval_cascade_mode(mode.upper(), ev_cal, ev_tst, qc, "min_mrg", tf1)
        _, fm, _, _ = eval_cascade_mode(mode.upper(), ev_cal, ev_tst, qc, "fok_max", tf1)
        _, fs, _, _ = eval_cascade_mode(mode.upper(), ev_cal, ev_tst, qc, "fok_sum", tf1)
        if mode in ("strict", "fast"):
            taus_clean[mode] = round(tc, 4)
            taus_mrg[mode] = round(-dm, 3) if dm > -1e10 else 999.0
            taus_fok[mode] = round(fm, 4) if fm > -1e10 else -999.0

    print(f"\nTotal v3.5 training + eval time: {(time.time() - t_all) / 60.0:.1f} min")
    export_v35(model, emb_f32, ortho_f32, canon_id, taus_clean, taus_fok, taus_mrg, out_prefix="model/v35")


if __name__ == "__main__":
    main()
