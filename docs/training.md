# Training the ANE Engram Cascade

Prebuilt weights are published on Hugging Face at
[`ctrltokyo/privacy-filter-ane-engram`](https://huggingface.co/ctrltokyo/privacy-filter-ane-engram)
and downloaded automatically by `make setup`:

```sh
hf download ctrltokyo/privacy-filter-ane-engram --local-dir model --exclude README.md
```

To retrain or customize the ANE cascade on your own domain, offline distillation
runs on PyTorch MPS + `coremltools` inside a git-ignored `train/.venv` (the
C/Objective-C `pf` runtime has zero Python or CoreML runtime dependencies).

## Environment Setup

```sh
uv venv --python python3.11 train/.venv
uv pip install --python train/.venv/bin/python \
  torch numpy safetensors coremltools datasets huggingface_hub
```

## 1. Build & Teacher-Label the Distillation Corpus

`./pf --dump-teacher` saves compact binary shards containing exact 33-class
Viterbi BIOES tags plus 9-channel continuous teacher probabilities (`p_any` +
8 category probabilities) at ~95–115k tok/s on Metal+SME2:

```sh
train/.venv/bin/python train/build_corpus.py
train/.venv/bin/python train/build_corpus_v2.py

./pf --no-screen --lines --stats --dump-teacher train/data/train_r1.bin  -f train/data/train_r1.txt
./pf --no-screen --lines --stats --dump-teacher train/data/train_v2a.bin -f train/data/train_v2a.txt
./pf --no-screen --lines --stats --dump-teacher train/data/train_v2b.bin -f train/data/train_v2b.txt
./pf --no-screen --lines --stats --dump-teacher train/data/mine_pool.bin -f train/data/mine_pool.txt
./pf --no-screen --lines --stats --dump-teacher train/data/calib.bin     -f train/data/calib.txt
./pf --no-screen --lines --stats --dump-teacher train/data/test.bin      -f train/data/test.txt
```

Generate the 60,000 counterfactual hard-boundary documents (`ArtDistill` shards
covering public-vs-private names, real secrets vs hashes/UUIDs/placeholders,
multi-clause addresses, and dense multi-entity tickets/logs/JSON):

```sh
PYTHONPATH=train train/.venv/bin/python -u train/build_artdistill_v35.py
PYTHONPATH=train train/.venv/bin/python -u train/build_artdistill_v4.py
```

## 2. Distill, Calibrate & Export the ANE Cascade

The training pipeline distills the 4-layer `ALiBi-CCAA` + 8-head Token &
Byte-Polynomial Engram backbone on `train_r1 + train_v2a + train_v2b +
artdistill_*` (48M tokens total, using active easy-window pruning), trains the
multi-scale FP16-safe Decoupled Feeling-of-Knowing (FoK) 34th channel on
strictly unseen `mine_pool.bin`, calibrates `ultra` / `strict` / `fast` /
`turbo` thresholds on `calib.bin`, evaluates strictly out-of-sample on
`test.bin`, and compiles clean FP16 `.mlmodelc` graphs for `B=1` and `B=16`:

```sh
# 1. Base Engram backbone (~42 min on M4 Max MPS)
PYTHONPATH=train train/.venv/bin/python -u train/train_screener_v3.py
# 2. Counterfactual fine-tune + initial FoK warm-start (~10 min)
PYTHONPATH=train train/.venv/bin/python -u train/train_screener_v35.py
# 3. 4L-CCAA + 8-head Byte-Polynomial Engram distillation (~22 min)
PYTHONPATH=train train/.venv/bin/python -u train/train_screener_v4.py
# 4. Multi-scale FP16-safe Decoupled FoK calibration & FP16 B=1/B=16 export (~3 min)
PYTHONPATH=train train/.venv/bin/python -u train/upgrade_fok.py
```

Move the exported runtime assets into `model/`:

- `pf_screener_b1.mlmodelc`, `pf_screener_b16.mlmodelc` (~4.6 MiB each, FP16 MIL graphs)
- `pf_screener_emb.f16` (98 MiB, folded teacher embedding + 24-dim orthographic prior)
- `pf_screener_engram.q8` (66 MiB, lossless per-row INT8 + FP16-scale 8-head table)
- `pf_screener_canon.u32` (3.1 MiB, packed canonical ID + byte prefix/suffix + shape tables)
- `pf_screener.json` (model metadata + calibrated conformal thresholds)

## Verification & Research Scripts

- `train/verify_v3_parity.py` — PyTorch FP32 vs CoreML FP16 logit & argmax parity check.
- `train/eval_v3_deferral_scores.py` — Deferral score comparison (`min_margin`, union-bound risk, entropy, Mondrian risk).
- `train/bench_v4_archs.py` & `train/bench_direct_ane.m` — Direct `_ANEClient` microbenchmarks.
- `train/probe_nestone.py` — Intermediate-layer early-exit probe on `pf`'s 8-layer 1.5B MoE.
