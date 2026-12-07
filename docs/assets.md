# Data and Weights

## Availability

| Asset | Source or access | Repository location |
|---|---|---|
| PALA acquisitions and localization benchmark | [OPULM PALA v1.1 on Zenodo](https://doi.org/10.5281/zenodo.4343435) | Download upstream files separately |
| PALA processing toolbox | [Official PALA repository](https://github.com/AChavignon/PALA) | Run the upstream processing tools separately |
| Processed PALA tracking CSVs and training schedule | Experiment-specific exports; no public download is currently available | `data/pala/` |
| PPO seed-3 inference weights | [v1.0.0 inference archive](https://github.com/yhfj777/rl/releases/download/v1.0.0/microbubble-inference-weights.zip) | `checkpoints/ppo_seed3.pt` |
| GRU-MT seed-2 inference weights | [v1.0.0 inference archive](https://github.com/yhfj777/rl/releases/download/v1.0.0/microbubble-inference-weights.zip) | `checkpoints/grumt_seed2.pt` |
| GRU-MT network definition | Obtain the authors' `net_gru.py` associated with [the original article](https://doi.org/10.1109/TUFFC.2024.3424955) | `external/grumt/net_gru.py` |
| Vessel perturbation CSVs | Experiment-specific Scene04 inputs; public distribution is pending source/permission confirmation | `data/vessel/{clean,mild,medium,hard}/` |
| Hard stress training CSV and seed-0 initialization | Experiment-specific integration-test inputs; no public download is currently available | See integration-test paths below |
| Installation example | Generate with `scripts/make_example.py` | `outputs/example/` |

The Zenodo archive supplies upstream PALA data, not the processed tracking
CSVs used in the manuscript. Conversion, split assignment and normalization
are described in the manuscript and [data format](data.md).

Download the inference archive from [Releases](https://github.com/yhfj777/rl/releases/tag/v1.0.0)
and extract it at the repository root, then run
`python scripts/check_assets.py --group weights`.
Processed CSV availability is listed separately above. The source repository
includes the synthetic example generator, training/inference code, and scoring tools.

## File Layout

```text
checkpoints/
  ppo_seed3.pt
  grumt_seed2.pt
  initialization_seed0.pt
data/
  pala/
    train/                         # independently processed training segments
    test/seg_01_block18_noise40.csv
    validation.csv
    episode_order.json
  vessel/hard/
    motion_seg01.csv                # through motion_seg08.csv
  stress/hard/train_tracks.csv
external/grumt/
  net_gru.py
```

`episode_order.json` lists training segments in execution order, using paths
relative to the JSON file. Keep the manuscript's training, validation and test
splits separate. Alternative layouts can be passed to the launchers explicitly.

## Verify Experiment Inputs

`configs/assets.json` records SHA-256 values for the evaluation inputs and
prepared inference weights. The inference exports preserve every model tensor
and the required PPO configuration; optimizer state, training histories and
machine-specific paths are omitted. Their file hashes differ from the original
training snapshots recorded in `reproduction_results.json`. The manifest links
each inference export to its original checkpoint hash.
Use the original training snapshots when resuming training.

The checker reads file bytes without deserializing checkpoints.

```bash
python scripts/check_assets.py --group weights
python scripts/check_assets.py --group vessel-geometric
python scripts/check_assets.py --group vessel-ppo
python scripts/check_assets.py --group vessel-grumt
python scripts/check_assets.py --group pala-ppo
python scripts/check_assets.py --group pala-grumt
python scripts/check_assets.py --group paper-tests
```

A missing or mismatched file produces a nonzero exit status. `--root PATH`
checks the same layout in another directory. The vessel groups identify the
eight Hard inputs; Clean, Mild and Medium use their own CSVs.

## Integration Tests

Point these variables at the retained hard training set and initialization
checkpoint before running the paper suite.

PowerShell:

```powershell
$env:TRACKING_TEST_DATA = (Resolve-Path "data/stress/hard").Path
$env:TRACKING_TEST_CHECKPOINT = (Resolve-Path "checkpoints/initialization_seed0.pt").Path
python scripts/run.py paper test -q
```

Linux/macOS:

```bash
TRACKING_TEST_DATA="$PWD/data/stress/hard" \
TRACKING_TEST_CHECKPOINT="$PWD/checkpoints/initialization_seed0.pt" \
python scripts/run.py paper test -q
```

Dataset attribution and redistribution terms are separate from the source-code
license. The original GRU-MT network definition is kept outside version control.
