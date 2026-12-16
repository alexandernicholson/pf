#!/usr/bin/env python3
"""Train Screener v4: 4-Layer CCAA (2 Conv + 2 ALiBi-Attn) + 8-Head Token & Byte-Polynomial Engram
+ Trace-Driven ArtDistill v4 + Decoupled Type-2 FoK + FP16 & Conv-Only W8A8 Verification."""
import json
import os
import shutil
import subprocess
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import coremltools as ct
import coremltools.optimize.coreml as cto
import coremltools.optimize.coreml.experimental as ctoe

from screener_v2 import load_teacher_embedding, W_WIN
from screener_v3 import VOCAB, C_DIM, FF_DIM, D_MEM, ENGRAM_SLOTS
from screener_v35 import N_OUT_V35
from screener_v4 import (
    ScreenerV4TrainModel, N_HEADS_V4, INV_SQRT8,
    build_vocab_tables_v4, compute_engram_hashes_v4_np,
)
from train_screener import load_teacher_bin, pack_windows, build_amask_batch, COREMLC, CATS, GAP_TOK
from train_screener_v3 import batch_loss_v3, viterbi_bioes_np, extract_spans
from train_screener_v35 import fok_loss_fn, eval_cascade_mode


@torch.no_grad()
def select_hard_windows_v4(model, packed, tables, device, batch_size=256):
    canon_id, pref3, suff3, shape = tables
    model.eval()
    N = packed["ids"].shape[0]
    is_hard = np.zeros(N, dtype=bool)
    for i0 in range(0, N, batch_size):
        i1 = min(i0 + batch_size, N)
        ids_np = packed["ids"][i0:i1]
        seg_np = packed["seg"][i0:i1]
        h_np = compute_engram_hashes_v4_np(ids_np, seg_np, canon_id, pref3, suff3, shape)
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
        hard = has_err | ((tags.max(dim=1).values == 0) & (lg_any.max(dim=1).values > -4.5)) | (min_mrg < 3.5)
        is_hard[i0:i1] = hard.cpu().numpy()
    return np.where(is_hard)[0]


def train_stage1_epoch_v4(model, packed, tables, opt, sched, device, sample_idx, batch_size=128, tag=""):
    canon_id, pref3, suff3, shape = tables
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
        h_np = compute_engram_hashes_v4_np(ids_np, seg_np, canon_id, pref3, suff3, shape)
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
          f"time={dt:.1f}s ({len(perm) * W_WIN / max(dt, 1e-3) / 1e3:.0f}k tok/s)", flush=True)


def train_fok_only_epoch_v4(model, packed, tables, opt, sched, device, batch_size=128, tag=""):
    canon_id, pref3, suff3, shape = tables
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
        h_np = compute_engram_hashes_v4_np(ids_np, seg_np, canon_id, pref3, suff3, shape)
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
        if sched is not None:
            sched.step()
        tot_l += float(loss.item())
        n_st += 1
    dt = time.time() - t0
    print(f"  [{tag}] fok_loss={tot_l / max(n_st, 1):.5f} time={dt:.1f}s", flush=True)


@torch.no_grad()
def eval_v4_full(model, packed, docs, tables, device, batch_size=128):
    canon_id, pref3, suff3, shape = tables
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
        h_np = compute_engram_hashes_v4_np(ids_np, seg_np, canon_id, pref3, suff3, shape)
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


class StaticV4Wrap(nn.Module):
    def __init__(self, core: nn.Module, B: int):
        super().__init__()
        self.core = core
        self.B = B

    def forward(self, x, e_mem, vmask, amask):
        return self.core(x, e_mem, vmask, amask, self.B)


@torch.no_grad()
def build_real_calib_samples(emb_f16, eng_f32, packed, tables, B=16, n_batches=24):
    """Build real FP16 calibration samples from calib.bin for Conv-Only W8A8 activation quantization."""
    canon_id, pref3, suff3, shape = tables
    samples = []
    N = packed["ids"].shape[0]
    step = max(1, (N - B) // n_batches)
    for bi in range(n_batches):
        i0 = bi * step
        i1 = i0 + B
        if i1 > N:
            break
        ids_np = packed["ids"][i0:i1]
        seg_np = packed["seg"][i0:i1]
        vm_np = packed["vmask"][i0:i1]
        h_np = compute_engram_hashes_v4_np(ids_np, seg_np, canon_id, pref3, suff3, shape)
        # Folded emb lookup [B, W, C] -> [B, C, 1, W]
        x_np = emb_f16[ids_np].transpose(0, 2, 1)[:, :, None, :].astype(np.float16)
        # Engram 8-head lookup [B, 8, W, D_MEM] -> sum * INV_SQRT8 -> [B, D_MEM, 1, W]
        em = eng_f32[h_np].sum(axis=1) * INV_SQRT8
        em_np = (em.transpose(0, 2, 1)[:, :, None, :] * vm_np[:, None, None, :]).astype(np.float16)
        am_np = build_amask_batch(torch.from_numpy(seg_np)).numpy().astype(np.float16)
        samples.append({
            "x": x_np,
            "e_mem": em_np,
            "vmask": vm_np[:, None, None, :].astype(np.float16),
            "amask": am_np,
        })
    return samples


def export_v4(model, emb_f32, ortho_f32, tables, pk_cal, taus_clean, taus_fok, taus_mrg, out_prefix="model/v4"):
    canon_id, pref3, suff3, shape = tables
    os.makedirs(out_prefix, exist_ok=True)
    emb_f16 = model.fold_embedding_f16(emb_f32, ortho_f32)
    emb_f16.tofile(os.path.join(out_prefix, "pf_screener_emb.f16"))

    # Pack 4 uint32 tables [canon_id, pref3, suff3, shape] -> 3.2 MB single file!
    packed_canon = np.concatenate([
        canon_id.astype(np.uint32),
        pref3.astype(np.uint32),
        suff3.astype(np.uint32),
        shape.astype(np.uint32),
    ])
    packed_canon.tofile(os.path.join(out_prefix, "pf_screener_canon.u32"))

    q_i8, sc_f16 = model.quantize_engram_int8()
    row_dt = np.dtype([("scale", "<f2"), ("q", "i1", (D_MEM,))])
    packed_eng = np.empty(ENGRAM_SLOTS, dtype=row_dt)
    packed_eng["scale"] = sc_f16
    packed_eng["q"] = q_i8
    packed_eng.tofile(os.path.join(out_prefix, "pf_screener_engram.q8"))
    # Reconstruct quantized engram f32 for exact W8A8 calibration parity
    eng_q_f32 = q_i8.astype(np.float32) * sc_f16.astype(np.float32)[:, None]

    core_cpu = model.core.cpu().eval()
    w8a8_b16_used = False
    for B in (1, 16):
        wrap = StaticV4Wrap(core_cpu, B).eval()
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

        # For B=16, test Conv-Only W8A8 parity on real calib.bin batches; adopt ONLY if >99.6% argmax agree!
        chosen = mlm
        if B == 16:
            try:
                samples = build_real_calib_samples(emb_f16, eng_q_f32, pk_cal, tables, B=16, n_batches=24)
                w_cfg = cto.OptimizationConfig(
                    op_type_configs={"conv": cto.OpLinearQuantizerConfig(mode="linear_symmetric", dtype="int8")}
                )
                a_cfg = cto.OptimizationConfig(
                    op_type_configs={"conv": ctoe.OpActivationLinearQuantizerConfig(mode="linear_symmetric")}
                )
                mlm_q = cto.linear_quantize_weights(mlm, config=w_cfg)
                mlm_q = ctoe.linear_quantize_activations(mlm_q, config=a_cfg, sample_data=samples[:16])
                # Verify parity on held-out calib batches 16..23
                agrees, diffs, fok_diffs = [], [], []
                for s in samples[16:]:
                    pf_out = mlm.predict(s)["logits"].astype(np.float32)
                    pq_out = mlm_q.predict(s)["logits"].astype(np.float32)
                    vm_m = s["vmask"][:, 0, 0, :] > 0.5
                    diffs.append(float(np.abs(pf_out[:, :33, 0, :] - pq_out[:, :33, 0, :]).mean()))
                    fok_diffs.append(float(np.abs(pf_out[:, 33, 0, :] - pq_out[:, 33, 0, :]).mean()))
                    eq = (pf_out[:, :33, 0, :].argmax(axis=1) == pq_out[:, :33, 0, :].argmax(axis=1))
                    agrees.append(float(eq[vm_m].mean()) * 100.0)
                mean_ag = float(np.mean(agrees))
                mean_df = float(np.mean(diffs))
                mean_fd = float(np.mean(fok_diffs))
                print(f"[W8A8 B=16 Parity] argmax_agree={mean_ag:.3f}% | logit_diff={mean_df:.4f} | fok_diff={mean_fd:.4f}", flush=True)
                if mean_ag >= 99.60 and mean_df < 0.25 and mean_fd < 0.25:
                    chosen = mlm_q
                    w8a8_b16_used = True
                    print("[W8A8 B=16] PASSED strict parity gate -> shipping Conv-Only W8A8 for B=16!", flush=True)
                else:
                    print("[W8A8 B=16] Below strict parity gate -> shipping clean FP16 for B=16!", flush=True)
            except Exception as e:
                print(f"[W8A8 B=16] Quantization skipped ({e}) -> shipping FP16!", flush=True)

        pkg = f"train/checkpoints/pf_screener_v4_b{B}.mlpackage"
        if os.path.exists(pkg):
            shutil.rmtree(pkg)
        chosen.save(pkg)
        mc_src = f"train/checkpoints/pf_screener_v4_b{B}.mlmodelc"
        mc_dst = os.path.join(out_prefix, f"pf_screener_b{B}.mlmodelc")
        subprocess.run(["rm", "-rf", mc_src, mc_dst], check=True)
        subprocess.run([COREMLC, "compile", pkg, "train/checkpoints"], check=True)
        subprocess.run(["mv", mc_src, mc_dst], check=True)
        shutil.rmtree(pkg, ignore_errors=True)
        print(f"Compiled {mc_dst} ({'W8A8' if (B == 16 and w8a8_b16_used) else 'FP16'})", flush=True)

    meta = {
        "version": 4,
        "arch": "engram8_bytepoly_ccaa_4l_33cls_fok",
        "quant_b16": "conv_w8a8" if w8a8_b16_used else "fp16",
        "vocab": VOCAB,
        "c_dim": C_DIM,
        "ff_dim": FF_DIM,
        "d_mem": D_MEM,
        "engram_slots": ENGRAM_SLOTS,
        "engram_heads": N_HEADS_V4,
        "w_win": W_WIN,
        "gap_tok": GAP_TOK,
        "n_out": N_OUT_V35,
        "thresholds_logit": taus_clean,
        "thresholds_direct_margin": taus_mrg,
        "thresholds_fok_max": taus_fok,
    }
    with open(os.path.join(out_prefix, "pf_screener.json"), "w") as f:
        json.dump(meta, f, indent=2)
    print(f"Wrote {out_prefix}/pf_screener.json: {meta}", flush=True)


def main():
    torch.manual_seed(42)
    np.random.seed(42)
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    t_all = time.time()

    canon_id, pref3, suff3, shape, ortho_f32, _ = build_vocab_tables_v4("model/o200k_base.tiktoken")
    tables = (canon_id, pref3, suff3, shape)
    emb_f32 = load_teacher_embedding("model/model.safetensors")

    model = ScreenerV4TrainModel(emb_f32, ortho_f32, C_DIM, FF_DIM, D_MEM).to(device)
    model.load_v35_warmstart("train/checkpoints/screener_v35_final.pt", device)

    docs_base = (
        load_teacher_bin("train/data/train_r1.bin") +
        load_teacher_bin("train/data/train_v2a.bin") +
        load_teacher_bin("train/data/train_v2b.bin")
    )
    docs_art35 = load_teacher_bin("train/data/artdistill_v35.bin")
    docs_art4  = load_teacher_bin("train/data/artdistill_v4.bin")
    docs_mine  = load_teacher_bin("train/data/mine_pool.bin")
    docs_cal   = load_teacher_bin("train/data/calib.bin")
    docs_tst   = load_teacher_bin("train/data/test.bin")

    pk_base = pack_windows(docs_base)
    pk_art  = pack_windows(docs_art35 + docs_art4)
    pk_mine = pack_windows(docs_mine)
    pk_cal  = pack_windows(docs_cal)
    pk_tst  = pack_windows(docs_tst)

    print("\n=== Active Easy-Window Pruning on Base Train Corpus ===")
    hard_base = select_hard_windows_v4(model, pk_base, tables, device)
    all_base = np.arange(pk_base["ids"].shape[0], dtype=np.int64)
    easy_mask = np.ones(len(all_base), dtype=bool)
    easy_mask[hard_base] = False
    easy_idx = all_base[easy_mask]
    replay_idx = np.random.choice(easy_idx, size=max(1, int(0.30 * len(easy_idx))), replace=False)

    pk_s1 = {
        k: np.concatenate([pk_base[k], pk_art[k]], axis=0)
        for k in ("ids", "vmask", "seg", "tags", "probs")
    }
    off_art = pk_base["ids"].shape[0]
    art_idx = np.arange(off_art, off_art + pk_art["ids"].shape[0], dtype=np.int64)
    s1_idx = np.concatenate([hard_base, replay_idx, art_idx, art_idx])
    print(f"Stage-1 windows: {len(s1_idx):,} (hard={len(hard_base):,}, 30%-replay={len(replay_idx):,}, "
          f"2x-ArtDistill35+4={2*len(art_idx):,}) vs {len(all_base):,} base!", flush=True)

    # Stage 1: 3 Pruned Epochs with differential LRs (higher LR on new 4th ALiBi layer b3 & Byte-Engram!)
    bs = 128
    ep_s1 = 3
    steps_s1 = ep_s1 * (len(s1_idx) // bs)
    b3_p  = [p for n, p in model.named_parameters() if n.startswith("core.b3.")]
    fok_p = [p for n, p in model.named_parameters() if n.startswith("core.fok_head.")]
    eng_p = [model.engram.weight]
    bb_p  = [p for n, p in model.named_parameters()
             if not n.startswith("core.b3.") and not n.startswith("core.fok_head.") and "engram" not in n]

    opt1 = torch.optim.AdamW([
        {"params": bb_p,  "lr": 4.0e-4, "weight_decay": 1e-2},
        {"params": b3_p,  "lr": 1.2e-3, "weight_decay": 1e-2},
        {"params": eng_p, "lr": 6.0e-4, "weight_decay": 2e-2},
        {"params": fok_p, "lr": 2.0e-3, "weight_decay": 1e-2},
    ])
    sched1 = torch.optim.lr_scheduler.CosineAnnealingLR(opt1, T_max=steps_s1, eta_min=2e-5)

    print(f"\n=== Stage 1: v4 4L-CCAA + 8-Head Byte-Engram Training ({ep_s1} pruned epochs) ===", flush=True)
    best_f1 = -1.0
    best_sd = None
    for ep in range(1, ep_s1 + 1):
        train_stage1_epoch_v4(model, pk_s1, tables, opt1, sched1, device, s1_idx, batch_size=bs, tag=f"V4-S1 ep {ep}/{ep_s1}")
        ev_c = eval_v4_full(model, pk_cal, docs_cal, tables, device)
        tp_c, fp_c, fn_c = int(ev_c["tp"].sum()), int(ev_c["fp"].sum()), int(ev_c["fn"].sum())
        f1_c = 200.0 * tp_c / max(2 * tp_c + fp_c + fn_c, 1)
        print(f"  [Calib ep {ep}] Standalone F1={f1_c:.2f}% (TP={tp_c} FP={fp_c} FN={fn_c})", flush=True)
        if f1_c > best_f1:
            best_f1 = f1_c
            best_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()
                       if k not in ("emb_frozen", "ortho_frozen")}

    if best_sd is not None:
        model.load_state_dict(best_sd, strict=False)
        print(f"Loaded best Stage-1 checkpoint (calib F1={best_f1:.2f}%)", flush=True)

    # Stage 2: Freeze Type-1 completely; train ONLY Decoupled Type-2 FoK head on STRICTLY UNSEEN mine_pool!
    print("\n=== Stage 2: Decoupled Type-2 FoK Training on Strictly Unseen mine_pool (8 epochs) ===", flush=True)
    for n, p in model.named_parameters():
        p.requires_grad = ("fok_head" in n)
    ep_s2 = 8
    steps_s2 = ep_s2 * (pk_mine["ids"].shape[0] // bs)
    opt2 = torch.optim.AdamW(fok_p, lr=1.5e-3, weight_decay=1e-2)
    sched2 = torch.optim.lr_scheduler.CosineAnnealingLR(opt2, T_max=steps_s2, eta_min=1e-4)
    for ep in range(1, ep_s2 + 1):
        train_fok_only_epoch_v4(model, pk_mine, tables, opt2, sched2, device, batch_size=bs, tag=f"V4-FoK ep {ep}/{ep_s2}")

    sd_save = {k: v.half() if k == "engram.weight" else v
               for k, v in model.state_dict().items()
               if k not in ("emb_frozen", "ortho_frozen")}
    torch.save(sd_save, "train/checkpoints/screener_v4_final.pt")

    # Final Evaluation on strictly held-out calib.bin -> test.bin
    print("\n=== Evaluating v4 (4L CCAA + 8-Head Byte-Engram + ArtDistill v4 + FoK) on Frozen Unseen test.bin ===", flush=True)
    ev_cal = eval_v4_full(model, pk_cal, docs_cal, tables, device)
    ev_tst = eval_v4_full(model, pk_tst, docs_tst, tables, device)

    tp_a, fp_a, fn_a = int(ev_tst["tp"].sum()), int(ev_tst["fp"].sum()), int(ev_tst["fn"].sum())
    print(f"Standalone v4 ANE33 Exact-Span F1: {200.0*tp_a/max(2*tp_a+fp_a+fn_a,1):.2f}% (was v3.5: 89.62%, v3: 88.91%)", flush=True)
    for k in range(8):
        p = ev_tst["cat_tp"][k] / max(ev_tst["cat_tp"][k] + ev_tst["cat_fp"][k], 1)
        r = ev_tst["cat_tp"][k] / max(ev_tst["cat_tp"][k] + ev_tst["cat_fn"][k], 1)
        f1 = 200.0 * p * r / max(p + r, 1e-9)
        print(f"  {CATS[k]:16s}: F1={f1:6.2f}% (P={100*p:6.2f}% R={100*r:6.2f}%)", flush=True)

    taus_clean, taus_fok, taus_mrg = {}, {}, {}
    p_scores = np.sort(ev_cal["max_any"][ev_cal["has_pii"] == 1])
    taus_clean["ultra"] = round(float(p_scores[0] - 0.10), 4)
    taus_fok["ultra"] = -999.0
    taus_mrg["ultra"] = 999.0

    for mode, qc, tf1 in [("strict", 0.0018, 99.75), ("fast", 0.0050, 99.45), ("turbo", 0.0050, 99.00)]:
        print(f"\n--- Mode: {mode.upper()} (target_direct_F1={tf1:.2f}%) ---", flush=True)
        tc, dm, _, _ = eval_cascade_mode(mode.upper(), ev_cal, ev_tst, qc, "min_mrg", tf1)
        _, fm, _, _ = eval_cascade_mode(mode.upper(), ev_cal, ev_tst, qc, "fok_max", tf1)
        _, fs, _, _ = eval_cascade_mode(mode.upper(), ev_cal, ev_tst, qc, "fok_sum", tf1)
        if mode in ("strict", "fast"):
            taus_clean[mode] = round(tc, 4)
            taus_mrg[mode] = round(-dm, 3) if dm > -1e10 else 999.0
            taus_fok[mode] = round(fm, 4) if fm > -1e10 else -999.0

    print(f"\nTotal v4 training + eval time: {(time.time() - t_all) / 60.0:.1f} min", flush=True)
    export_v4(model, emb_f32, ortho_f32, tables, pk_cal, taus_clean, taus_fok, taus_mrg, out_prefix="model/v4")


if __name__ == "__main__":
    main()
