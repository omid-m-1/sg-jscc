# SG-JSCC

## Historical nine-shift benchmark

Evaluation distances are **3, 7, 15, and 19**. The pilot evaluates the existing methods on the original test protocol:

| Setting | Value |
|---|---|
| Seeds | 5101, 5107, 5113, 5119, 5123 |
| Physical test shots | 100 per regime per seed, 2,000 per distance |
| Noise | Sparse fault family, one regime per whole shot |
| Marginal phase-error rate | 0.10 |
| Source and test pair-fault rates | 0.095 and 0.099 |

Each shot belongs to one of four physical regimes. The summary reweights the four measured regime LERs using each of the original nine shift mixtures, then averages the nine LERs with equal weight. The worst LER is the largest of the nine. Training and calibration use the original package's settings.

## Install

```bash
unzip SG-JSCC_nine_shifts.zip
cd SG-JSCC
python3 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
```

## Verify

```bash
python reproduce.py --profile smoke --out runs/smoke --workers 64 --mwpm required
python source/test_fisher.py --run-dir runs/smoke
python source/test_susceptibility.py --run-dir runs/smoke
python source/check_mwpm.py --distances 3 7 15 19
```

## Run from scratch

```bash
mkdir -p runs
nohup python -u reproduce.py --profile pilot --out runs/pilot \
  --workers 64 --mwpm required > runs/pilot.log 2>&1 &
tail -f runs/pilot.log
```

The full evaluation has 20 independent jobs. Use a new output directory for each run.

## Evaluate existing checkpoints

Replace `/path/to/existing/runs/pilot` with an existing pilot directory containing the models and calibration files.

```bash
python -u run_benchmark.py --run-dir /path/to/existing/runs/pilot \
  --out runs/nine_shifts_eval --workers 64 --mwpm required
```

## Output files

Read these files under `runs/pilot/benchmark/global/` for the from-scratch run or `runs/nine_shifts_eval/global/` for the checkpoint evaluation:

| File | Contents |
|---|---|
| `summary.csv` | Mean and worst LER across the nine shifts |
| `scenarios.csv` | LER for each shift |
| `paired.csv` | Paired method comparisons |
| `d*_s*.json` | Per-shot labels and decoder decisions |

`logical proposal` uses the calibrated SG-JSCC adjustment strength. The `raw` suffix denotes strength 1.
