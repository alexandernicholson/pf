# Training the ANE `v4` 4L-CCAA + 8-Head Byte-Engram + Decoupled FoK Cascade

Prebuilt weights are available on Hugging Face at
[`ctrltokyo/privacy-filter-ane-engram`](https://huggingface.co/ctrltokyo/privacy-filter-ane-engram):

```sh
hf download ctrltokyo/privacy-filter-ane-engram --local-dir model --exclude README.md
```

To reproduce or retrain from scratch on your own domain, offline distillation
runs on PyTorch MPS + `coremltools` inside a git-ignored `train/.venv` (the
C/Obj-C `pf` runtime has zero Python or CoreML runtime dependencies).

## Environment Setup

```sh
uv venv --python python3.11 train/.venv
uv pip install --python train/.venv/bin/python \
  torch numpy safetensors coremltools datasets huggingface_hub
```

## 1. Build & Teacher-Label the 45.4M-Token Corpus

`./pf --dump-teacher` saves compact binary shards containing exact 33-class
Viterbi BIOES tags plus 9-channel continuous teacher probabilities (`p_any` +
8 category probabilities) at ~95–115k tok/s on Metal+SME2:

```sh
train/.venv/bin/python train/build_corpus.py
train/.venv/bin/python train/build_corpus_v2.py

./pf --lines --stats --dump-teacher train/data/train_r1.bin  -f train/data/train_r1.txt
./pf --lines --stats --dump-teacher train/data/train_v2a.bin -f train/data/train_v2a.txt
./pf --lines --stats --dump-teacher train/data/train_v2b.bin -f train/data/train_v2b.txt
./pf --lines --stats --dump-teacher train/data/mine_pool.bin -f train/data/mine_pool.txt
./pf --lines --stats --dump-teacher train/data/calib.bin     -f train/data/calib.txt
./pf --lines --stats --dump-teacher train/data/test.bin      -f train/data/test.txt
```

## 2. Train `v3` Engram-33 Base (~42 min on M4 Max MPS)

```sh
PYTHONPATH=train train/.venv/bin/python -u train/train_screener_v3.py
```

Produces `train/checkpoints/screener_v3_final.pt` (`1.87M` ALiBi-CCA +
FactorEngram backbone + `67.1M` 6-head bidirectional Engram table + folded
24-dim byte/orthographic prior).

## 3. Warm-Start `v3.5` with `ArtDistill` + Decoupled Type-2 FoK (~10.5 min)

Generates 24,000 counterfactual hard-boundary documents (public-vs-private
person twins, real secrets vs checksums/SHAs/UUIDs/placeholders, code/SQL/org
frames), teacher-labels them in ~9 seconds, actively prunes mastered windows,
and trains the decoupled 34th FoK channel on strictly unseen `mine_pool.bin`:

```sh
PYTHONPATH=train train/.venv/bin/python -u train/build_artdistill_v35.py
PYTHONPATH=train train/.venv/bin/python -u train/train_screener_v35.py
```

## 4. Warm-Start `v4` (`4L CCAA` + 8-Head Byte-Polynomial Engram + `ArtDistill v4`, ~22 min)

Generates 36,000 targeted counterfactual documents attacking `secret` +
lookalikes, multi-clause addresses, global/CJK names, and dense multi-entity
logs/JSON, warm-starts from `screener_v35_final.pt` with an identity-initialized
4th ALiBi attention layer (`b3`), trains 3 pruned Stage-1 epochs + 8 Stage-2 FoK
epochs on strictly unseen `mine_pool.bin`, and exports `model/v4/`:

```sh
PYTHONPATH=train train/.venv/bin/python -u train/build_artdistill_v4.py
PYTHONPATH=train train/.venv/bin/python -u train/train_screener_v4.py
```

Exported runtime assets land in `model/v35/` — move them into `model/`:

- `pf_screener_b1.mlmodelc`, `pf_screener_b16.mlmodelc` (~3.8 MiB each)
- `pf_screener_emb.f16` (98 MiB, folded teacher embedding + ortho prior)
- `pf_screener_engram.q8` (66 MiB, lossless per-row INT8 + FP16 scale)
- `pf_screener_canon.u32` (782 KiB, NFKC+lowercased canonical vocab map)
- `pf_screener.json` (model metadata + calibrated conformal thresholds)

## Verification & Research Scripts

- `train/verify_v3_parity.py` — PyTorch FP32 vs CoreML FP16 logit & argmax parity (`100.000%` argmax match, `mean_diff = 0.0016`).
- `train/eval_v3_deferral_scores.py` — System-1 temperature scaling & deferral score shootout (`min_margin`, union-bound risk, entropy, Mondrian risk).
- `train/bench_v3_engram.py` & `train/bench_direct_ane.m` — Direct `_ANEClient` FP16 and M4 W8A8 microbenchmarks.
- `train/probe_nestone.py` — `NestOne` intermediate-layer early-exit probe on `pf`'s 8-layer 1.5B MoE (`L3/8`–`L4/8` Coda probes).
