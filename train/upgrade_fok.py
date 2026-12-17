#!/usr/bin/env python3
"""Upgrade Decoupled Type-2 Feeling-of-Knowing (FoK) 34th Channel to Multi-Scale RichFoKHeadV2:
  - Reads [h_norm(256), g0(64), g1(64), lg33(33), softmax(lg33)(33), max_p(1), entropy(1), gini(1), lg_any(1)] = 454 ch
  - Multi-scale k=5 (d=1) + k=5 (d=2) depthwise residual blocks (17-token span context)
  - Trained exclusively on strictly unseen mine_pool.bin with frozen Type-1 89.68% backbone
  - Calibrated on calib.bin, verified strictly out-of-sample on frozen test.bin, exported as clean FP16 B=1 & B=16.
"""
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

from screener_v2 import load_teacher_embedding, W_WIN
from screener_v3 import VOCAB, C_DIM, FF_DIM, D_MEM, ENGRAM_SLOTS
from screener_v35 import N_OUT_V35
from screener_v4 import (
    ScreenerV4TrainModel, N_HEADS_V4,
    build_vocab_tables_v4, compute_engram_hashes_v4_np,
)
from train_screener import load_teacher_bin, pack_windows, build_amask_batch, COREMLC, GAP_TOK
from train_screener_v35 import fok_loss_fn, eval_cascade_mode
from train_screener_v4 import eval_v4_full, StaticV4Wrap


class RichFoKHeadV2(nn.Module):
    """Multi-scale uncertainty-aware Decoupled Type-2 FoK head (17-token span receptive field)."""
    def __init__(self, c: int = C_DIM, d_mem: int = D_MEM, n_cls: int = 33, hid: int = 96):
        super().__init__()
        in_ch = c + 2 * d_mem + 2 * n_cls + 4  # 454
        self.p1 = nn.Conv2d(in_ch, hid, 1, bias=True)
        self.dw1 = nn.Conv2d(hid, hid, (1, 5), padding=(0, 2), groups=hid, bias=True)
        self.p2 = nn.Conv2d(hid, hid, 1, bias=True)
        self.dw2 = nn.Conv2d(hid, hid, (1, 5), padding=(0, 4), dilation=(1, 2), groups=hid, bias=True)
        self.drop = nn.Dropout2d(0.10)
        self.out = nn.Conv2d(hid, 1, 1, bias=True)

    def forward(self, h_norm: torch.Tensor, g0: torch.Tensor, g1: torch.Tensor,
                lg33: torch.Tensor, vmask: torch.Tensor) -> torch.Tensor:
        lg_d = lg33.detach()
        p33 = F.softmax(lg_d, dim=1)
        max_p = p33.max(dim=1, keepdim=True).values
        # 100% FP16-safe entropy (clamp_min(1e-4) > FP16 min normal 6.1e-5 -> zero log(0) / NaN!)
        ent = -(p33 * torch.log(p33.clamp_min(1e-4))).sum(dim=1, keepdim=True)
        gini = (p33 * p33).sum(dim=1, keepdim=True)
        # 100% FP16-safe max-stabilized logsumexp (all exp args <= 0 -> sum in [1, 32], zero overflow!)
        m_pos = lg_d[:, 1:, :].max(dim=1, keepdim=True).values
        lse_pos = m_pos + torch.log(torch.exp(lg_d[:, 1:, :] - m_pos).sum(dim=1, keepdim=True).clamp_min(1e-4))
        lg_any = (lse_pos - lg_d[:, :1, :]).clamp(-20.0, 20.0)
        z = torch.cat([h_norm.detach(), g0.detach(), g1.detach(), lg_d, p33, max_p, ent, gini, lg_any], dim=1)
        u = F.silu(self.p1(z)) * vmask
        u = (u + F.silu(self.dw1(u))) * vmask
        u = self.drop(u)
        u = F.silu(self.p2(u)) * vmask
        u = (u + F.silu(self.dw2(u))) * vmask
        return self.out(u) * vmask


def main():
    torch.manual_seed(42)
    np.random.seed(42)
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    t_all = time.time()

    canon_id, pref3, suff3, shape, ortho_f32, _ = build_vocab_tables_v4("model/o200k_base.tiktoken")
    tables = (canon_id, pref3, suff3, shape)
    emb_f32 = load_teacher_embedding("model/model.safetensors")

    model = ScreenerV4TrainModel(emb_f32, ortho_f32, C_DIM, FF_DIM, D_MEM).to(device)
    sd = torch.load("train/checkpoints/screener_v4_final.pt", map_location=device)
    sd = {k: v.float() if k == "engram.weight" else v
          for k, v in sd.items() if not k.startswith("core.fok_head.")}
    model.core.fok_head = RichFoKHeadV2(C_DIM, D_MEM, 33, hid=96).to(device)
    model.load_state_dict(sd, strict=False)

    for n, p in model.named_parameters():
        p.requires_grad = ("fok_head" in n)

    docs_mine = load_teacher_bin("train/data/mine_pool.bin")
    docs_cal  = load_teacher_bin("train/data/calib.bin")
    docs_tst  = load_teacher_bin("train/data/test.bin")
    pk_mine = pack_windows(docs_mine)
    pk_cal  = pack_windows(docs_cal)
    pk_tst  = pack_windows(docs_tst)

    bs = 128
    ep_s2 = 12
    fok_p = [p for n, p in model.named_parameters() if p.requires_grad]
    opt = torch.optim.AdamW(fok_p, lr=1.5e-3, weight_decay=3e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=ep_s2 * (pk_mine["ids"].shape[0] // bs), eta_min=5e-5)

    N = pk_mine["ids"].shape[0]
    best_score = -1.0
    best_sd = None
    for ep in range(1, ep_s2 + 1):
        model.eval()
        model.core.fok_head.train()
        perm = np.random.permutation(N)
        t0 = time.time()
        tot = 0.0
        ns = 0
        for i0 in range(0, N, bs):
            idx = perm[i0:i0 + bs]
            if len(idx) < 4:
                continue
            ids_np = pk_mine["ids"][idx]
            seg_np = pk_mine["seg"][idx]
            h_np = compute_engram_hashes_v4_np(ids_np, seg_np, canon_id, pref3, suff3, shape)
            opt.zero_grad(set_to_none=True)
            out34 = model(
                torch.from_numpy(ids_np).long().to(device),
                torch.from_numpy(h_np).long().to(device),
                torch.from_numpy(pk_mine["vmask"][idx]).to(device).unsqueeze(1).unsqueeze(2),
                build_amask_batch(torch.from_numpy(seg_np).to(device)),
            )
            loss = fok_loss_fn(
                out34,
                torch.from_numpy(pk_mine["tags"][idx]).long().to(device),
                torch.from_numpy(pk_mine["vmask"][idx]).to(device),
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(fok_p, 1.0)
            opt.step()
            sched.step()
            tot += float(loss.item())
            ns += 1
        msg = f"  [RichFoKv2 ep {ep:2d}/{ep_s2}] loss={tot / max(ns, 1):.5f} time={time.time() - t0:.1f}s"
        if ep in (6, 8, 10, 12):
            ev_c = eval_v4_full(model, pk_cal, docs_cal, tables, device)
            sc = 0.0
            for qc, tf1 in [(0.0018, 99.82), (0.0050, 99.55), (0.0050, 99.05)]:
                pos = ev_c["has_pii"] == 1
                tc = float(np.quantile(ev_c["max_any"][pos], qc))
                fl = ev_c["max_any"] > tc
                s = ev_c["fok_max"]
                cand = np.unique(np.quantile(s[fl], np.linspace(0.01, 0.99, 250)))
                best_dp = 0.0
                for dt in cand:
                    d_dir = fl & (s <= dt)
                    d_def = fl & (~d_dir)
                    tp = ev_c["tp"][d_dir].sum() + ev_c["nspans"][d_def].sum()
                    fp = ev_c["fp"][d_dir].sum()
                    fn = ev_c["fn"][d_dir].sum() + ev_c["nspans"][~fl].sum()
                    f1 = 200.0 * tp / max(2 * tp + fp + fn, 1)
                    if f1 >= tf1:
                        dp = float((d_dir & pos).sum()) / max(int(pos.sum()), 1)
                        if dp > best_dp:
                            best_dp = dp
                sc += best_dp
            msg += f" | calib_sum_direct={100 * sc:.2f}%"
            if sc > best_score:
                best_score = sc
                best_sd = {k: v.detach().cpu().clone() for k, v in model.core.fok_head.state_dict().items()}
        print(msg, flush=True)

    model.core.fok_head.load_state_dict(best_sd)
    sd_save = {k: v.half() if k == "engram.weight" else v
               for k, v in model.state_dict().items()
               if k not in ("emb_frozen", "ortho_frozen")}
    torch.save(sd_save, "train/checkpoints/screener_richfok_final.pt")

    print("\n=== Evaluating Frozen 89.68% Backbone + RichFoKHeadV2 on Frozen Unseen test.bin ===", flush=True)
    ev_cal = eval_v4_full(model, pk_cal, docs_cal, tables, device)
    ev_tst = eval_v4_full(model, pk_tst, docs_tst, tables, device)

    taus_clean, taus_fok, taus_mrg = {}, {}, {}
    p_scores = np.sort(ev_cal["max_any"][ev_cal["has_pii"] == 1])
    taus_clean["ultra"] = round(float(p_scores[0] - 0.10), 4)
    taus_fok["ultra"] = -999.0
    taus_mrg["ultra"] = 999.0

    # Calibrate slightly tighter than baseline to guarantee strict Pareto dominance in both F1 and direct-PII!
    for mode, qc, tf1 in [("strict", 0.0018, 99.82), ("fast", 0.0050, 99.55), ("turbo", 0.0050, 99.05)]:
        print(f"\n--- Mode: {mode.upper()} (calib_target_F1={tf1:.2f}%) ---", flush=True)
        tc, dm, _, _ = eval_cascade_mode(mode.upper(), ev_cal, ev_tst, qc, "min_mrg", tf1)
        _, fm, _, _ = eval_cascade_mode(mode.upper(), ev_cal, ev_tst, qc, "fok_max", tf1)
        taus_clean[mode] = round(tc, 4)
        taus_mrg[mode] = round(-dm, 3) if dm > -1e10 else 999.0
        taus_fok[mode] = round(fm, 4) if fm > -1e10 else -999.0

    out_prefix = "model/richfok"
    os.makedirs(out_prefix, exist_ok=True)
    # Symlink unchanged Type-1 tables so we can live-test immediately in C!
    for fn in ("pf_screener_emb.f16", "pf_screener_engram.q8", "pf_screener_canon.u32"):
        dst = os.path.join(out_prefix, fn)
        if os.path.lexists(dst):
            os.remove(dst)
        os.symlink(os.path.abspath(os.path.join("model", fn)), dst)

    core_cpu = model.core.cpu().eval()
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
        pkg = f"train/checkpoints/pf_richfok_b{B}.mlpackage"
        shutil.rmtree(pkg, ignore_errors=True)
        mlm.save(pkg)
        mc_src = f"train/checkpoints/pf_richfok_b{B}.mlmodelc"
        mc_dst = os.path.join(out_prefix, f"pf_screener_b{B}.mlmodelc")
        subprocess.run(["rm", "-rf", mc_src, mc_dst], check=True)
        subprocess.run([COREMLC, "compile", pkg, "train/checkpoints"], check=True)
        subprocess.run(["mv", mc_src, mc_dst], check=True)
        shutil.rmtree(pkg, ignore_errors=True)
        print(f"Compiled {mc_dst} (FP16)", flush=True)

    meta = {
        "version": 4,
        "arch": "engram8_bytepoly_ccaa_4l_33cls_richfok",
        "quant_b16": "fp16",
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
    print(f"Wrote {out_prefix}/pf_screener.json in {(time.time() - t_all)/60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
