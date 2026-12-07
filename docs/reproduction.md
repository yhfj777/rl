# Reproducing the Manuscript Experiments

Start with [Data and weights](assets.md) and verify the required files before
running inference. [Environment](environment.md) lists the evaluated package
versions. `reproduction_results.json` provides reference counts and asset hashes.

## Experiment Map

The table below uses the manuscript's LaTeX labels.

| Manuscript evidence | Data and aggregation | Implementation and configuration | Verification scope |
|---|---|---|---|
| `tab:results`, Panel A: archived stress | Mild, Medium and Hard detection-space test sets; one archived PPO checkpoint and geometric methods | Archived stress/PALA evaluator, matching radius 2.0. Geometric settings: radius 8, confirmation 2, skip limit 3, unconfirmed death delay 1, confirmed death delay 1 for NN and 2 for Hungarian | Table mapped to retained evidence; inference not rerun. Complete historical PPO checkpoint/configuration pairing remains to be established |
| `tab:results`, Panel B: PALA | 56/12/12 separate training/validation/test segments, each 1,000 frames; ten seeds per method; pool test counts within a seed before computing metrics | `initialization` then `paper` for PPO; `configs/initialization.json` and `configs/pala_continuation.json`. GRU-MT uses `baselines/grumt` and an external network definition | PPO seed 3 and GRU-MT seed 2 checked on the complete first test segment; not a ten-seed table rerun |
| `tab:perturbation_metrics`: vessel trajectories | Four settings, each eight 1,000-frame segments; fixed PPO seed 3 and GRU-MT seed 2 | `scripts/run_vessel.py`, `configs/vessel.json`, `scripts/score_vessel.py`; PPO uses the `vessel` runtime | All four methods rerun on all eight Hard segments; all prediction coordinates/IDs and scoring counts match retained references |
| `tab:attention_rejection`: component comparison | Hard stress; five seeds for FULL, A1, AP and no optional rejection | `paper` runtime; separate architecture-specific initializations; `--structure A1` or `AP`; rejection control uses `configs/stress_no_optional_reject.json` | Source/configuration mapping checked; no five-seed retraining or full component-table rerun |
| Brain/kidney reconstruction figures | Archived experimental acquisitions and predictions; no reference trajectories | Archived reconstruction pipeline described in the manuscript | Qualitative evidence; not part of this numerical reproduction check |

Panel A's Hard PPO result (`J=0.6496`, `MOTA=0.6536`, `IDSW=2414`) and
the component table's FULL result (`J=0.6738 +/- 0.0028`) are different
experiments.
The PALA table reports PPO `J=0.6457 +/- 0.0010` and GRU-MT
`J=0.6647 +/- 0.0002`, aggregated over the test set and training seeds.

For component training, use `scripts/train_model.py` with `--runtime paper`
and `--structure FULL`, `A1`, or `AP`. Initialize each architecture separately.
Use `configs/stress_no_optional_reject.json` for the rejection control. The
workspace-dependent historical batch drivers are excluded from this repository.
The portable launchers accept data and segment schedules explicitly.

## Required Assets

See [Data and weights](assets.md) for download availability and file placement.

| Original evaluation asset | SHA-256 |
|---|---|
| PPO seed-3 final checkpoint | `c35cb02091d160b5e7dc814ba0e21ad80ae1be8e0598ae9810d74eba4357c67b` |
| GRU-MT seed-2 final checkpoint | `754a4b3f7707614ffc05020e4cc355e39ac22899320937a71c563cf8db419cf5` |
| External `net_gru.py` | `12176678bf76b41d2ac730b4b1aa76a2d75563dc58ddb6135c7f0e92ff9ac747` |
| PALA `seg_01_block18_noise40.csv` | `a3436ff29972949d5b1c4e35e7abed4f3d773118d06f8e7ade38cd7ff7bae7b0` |

The checkpoint hashes above identify the training snapshots used for the
recorded results. The prepared inference exports preserve their model tensors
and required inference settings while omitting training state and local paths.
`configs/assets.json` records export hashes and their source-checkpoint hashes.
The inference commands below use these export filenames.

The eight Hard input hashes are also recorded in `configs/assets.json`.
Use `python scripts/check_assets.py --group vessel-ppo` or `vessel-grumt`
to check the complete input set and model files. These hashes identify the
normalized, perturbed CSVs. See `data.md` for the reference-label convention.

## Vessel Hard: Eight Complete Segments

Run from the repository root, using a new output directory for each method:

```bash
python scripts/run_vessel.py --method ppo --level hard --data data/vessel/hard --output outputs/hard_ppo --checkpoint checkpoints/ppo_seed3.pt --device cpu
python scripts/run_vessel.py --method grumt --level hard --data data/vessel/hard --output outputs/hard_grumt --checkpoint checkpoints/grumt_seed2.pt --net external/grumt/net_gru.py --device cpu
python scripts/run_vessel.py --method hungarian --level hard --data data/vessel/hard --output outputs/hard_hungarian
python scripts/run_vessel.py --method nn --level hard --data data/vessel/hard --output outputs/hard_nn
```

Each command processes `motion_seg01.csv` through `motion_seg08.csv` and writes
`metrics.csv`. The reference results below were reproduced using CPU inference.

| Method | Association J | MOTA | IDSW | Point FP | Point FN | Point coverage |
|---|---:|---:|---:|---:|---:|---:|
| PPO | 0.6568 | 0.7310 | 19,904 | 55,517 | 76,444 | 0.8646 |
| GRU-MT | 0.5079 | 0.3949 | 155,709 | 160,365 | 25,546 | 0.9548 |
| Hungarian | 0.5094 | 0.4257 | 130,773 | 181,490 | 12,003 | 0.9787 |
| NN | 0.5069 | 0.4228 | 133,133 | 180,451 | 12,318 | 0.9782 |

All rows use 8,000 frames and 564,592 reference points. The 32 prediction files
match the retained references numerically in frame, identity, x and z, in row
order. Header names and CSV formatting need not be byte-identical. Rescoring
archived predictions and scoring new predictions give identical integer counts
for all four methods.

For PPO the edge counts are TP 407,347, FP 104,327 and FN 108,522.

Clean, Mild and Medium were not rerun in this check. They use their own input
files and the settings in `configs/vessel.json`; changing `--level` does not
generate perturbed data.

## PALA: Complete First Test Segment

PPO uses the paper runtime and a confirmed missed-frame limit of one:

```bash
python scripts/run.py paper evaluate --checkpoint checkpoints/ppo_seed3.pt --data data/pala/test/seg_01_block18_noise40.csv --ground-truth data/pala/test/seg_01_block18_noise40.csv --output outputs/pala_ppo_segment01.csv --metrics-json outputs/pala_ppo_segment01.json --device cpu --output-mode train_confirmed --observation-truth-mode label_blind --unconfirmed-single-hit-miss-frame-limit 1 --unconfirmed-multi-hit-miss-frame-limit 8 --confirmed-miss-frame-limit 1
```

All 21 recorded metrics match the archived seed-3 segment result exactly:
`J=0.6682585790950716`, `MOTA=0.5401666666666667`, point
`TP=14687, FP=4244, FN=3313`, `IDSW=720`, and edge
`TP=13573, FP=2959, FN=3779`.

GRU-MT uses its PALA training normalization, rather than its vessel transform:

```bash
python baselines/grumt/run.py --checkpoint checkpoints/grumt_seed2.pt --net external/grumt/net_gru.py --data data/pala/test/seg_01_block18_noise40.csv --output outputs/pala_grumt_segment01.csv --device cpu --origin-x -704.999465942383 --origin-z 175.011928081512 --scale 1389.994125366211 --gate 10 --max-disp 3 --min-points 2
python scripts/run.py paper score --predictions outputs/pala_grumt_segment01.csv --ground-truth data/pala/test/seg_01_block18_noise40.csv --threshold 2
```

The GRU-MT segment is a close, but not exact, historical reproduction:

| Quantity | Archived seed 2 | L20 rerun |
|---|---:|---:|
| Output points | 24,713 | 24,712 |
| Point TP / FN | 15,335 / 2,665 | 15,335 / 2,665 |
| Point FP | 9,378 | 9,377 |
| IDSW | 1,194 | 1,194 |
| Edge TP / FP / FN | 13,774 / 3,342 / 3,578 | 13,775 / 3,342 / 3,577 |
| Association J | 0.6656035565864502 | 0.6656518797719145 |
| MOTA | 0.26461111111111113 | 0.2646666666666667 |

CPU and CUDA give the same counts. The original experiment entry point and
the public wrapper also agree in the evaluated environment. The small difference
from the historical export is retained in the table above.

## Environment

Inference used Python 3.10.20, PyTorch 2.5.1+cu124, NumPy 2.2.6, pandas 2.3.3
and SciPy 1.15.3 on Linux. The server GPU is an NVIDIA L20.
These versions describe the verification runs. Complete environment records
for the original experiments are unavailable.

The verification scope for each manuscript experiment is listed in the
experiment map. Asset availability is maintained in [Data and weights](assets.md).
