# Microbubble Tracking

Code accompanying **Trajectory-Centered Reinforcement Learning for Microbubble
Association in Ultrasound Localization Microscopy**.

Software author: Yang Fan. Repository: https://github.com/yhfj777/rl.

The tracker uses recurrent motion encoding and candidate attention to link a
microbubble trajectory to a detection or reject the current candidates. The
repository includes supervised initialization, PPO continuation, nearest-neighbor
and Hungarian baselines, a GRU-MT tracking adapter, and point/association metrics.

[Data and weights](docs/assets.md) |
[Experiment commands](docs/reproduction.md) |
[Evaluation protocol](docs/protocols.md) |
[Validation](docs/validation.md)

## Installation

Use Python 3.10 or newer. Run commands from the repository root.

```bash
python -m venv .venv
```

Activate `.venv` using your shell, then install:

```bash
python -m pip install -r requirements-dev.txt
```

Choose a PyTorch build for your CPU or CUDA environment using the
[PyTorch installation guide](https://pytorch.org/get-started/locally/).
[Environment details](docs/environment.md) list the versions used for evaluation.

## Quick Start

Generate a small example and run the geometric baselines:

```bash
python scripts/make_example.py --output outputs/example
python scripts/run_vessel.py --method hungarian --level clean --data outputs/example --output outputs/example_hungarian --segments 1
python scripts/run_vessel.py --method nn --level clean --data outputs/example --output outputs/example_nn --segments 1
```

The example requires no downloads. It contains four trajectories over 24 frames
and six false detections.
Each geometric baseline should recover 96 reference points and 92 association
edges, with zero false positives, missed points, or identity switches.

## Code Layout

| Directory | Purpose |
|---|---|
| `engines/initialization/` | Supervised initialization runtime |
| `engines/paper/` | PPO continuation, candidate architecture variants and optional rejection control |
| `engines/vessel/` | Runtime used by the vessel perturbation inference scripts |
| `experiments/` | Architecture construction, checkpoint compatibility and reward helpers |
| `baselines/grumt/` | Reconstructed online GRU-MT tracker and feature adapter |
| `scripts/` | Portable launchers, stress generation and vessel scoring |
| `configs/` | Numerical training configurations and vessel inference settings |
| `docs/` | Data acquisition, experiment commands, evaluation and validation |

Use `initialization` for supervised initialization, `paper` for PPO continuation
and component comparisons, and `run_vessel.py` for vessel inference.
The [runtime map](docs/source_map.md) explains checkpoint compatibility and
policy-action recording.

## Training

Supply the input CSVs and initialization checkpoint described in
[Data and weights](docs/assets.md). File paths are passed on the command line.

```bash
python scripts/train_model.py --runtime initialization --config configs/initialization.json --data data/hard/train_tracks.csv --validation data/hard/val_tracks.csv --output outputs/init_seed0 --seed 0 --device cuda
python scripts/train_model.py --runtime paper --config configs/pala_continuation.json --data data/pala/train/segment01.csv --validation data/pala/validation.csv --initial-checkpoint outputs/init_seed0/checkpoints/best_val_model.pt --teacher-checkpoint outputs/init_seed0/checkpoints/best_val_model.pt --schedule data/pala/episode_order.json --output outputs/pala_seed0 --seed 0 --device cuda
```

`episode_order.json` is a JSON list of training CSV paths in episode order,
relative to that JSON file. Each segment is loaded as a separate episode; do not
combine independent segments that reuse frame or identity numbers.

Use `--structure A1` for single-head attention or `--structure AP` for
candidate mean pooling. Initialize each architecture separately before
continuation. `configs/stress_no_optional_reject.json` supplies the rejection
control settings and requires a FULL initialization and teacher checkpoint.

Use a new output directory for each run. To check the installation, reduce
`--episodes` and `--max-frames`. For manuscript experiments, use the supplied
configurations with the corresponding data splits and segment schedule.

## Inference

```bash
python scripts/check_assets.py --group vessel-ppo
python scripts/run_vessel.py --method ppo --level hard --data data/vessel/hard --output outputs/vessel_ppo_hard --checkpoint checkpoints/ppo_seed3.pt --device cpu
python scripts/run_vessel.py --method hungarian --level hard --data data/vessel/hard --output outputs/vessel_hungarian_hard
```

GRU-MT uses the authors' network definition as an external input:

```bash
python scripts/check_assets.py --group vessel-grumt
python scripts/run_vessel.py --method grumt --level hard --data data/vessel/hard --output outputs/vessel_grumt_hard --checkpoint checkpoints/grumt_seed2.pt --net external/grumt/net_gru.py --device cpu
```

Each command reads `motion_seg01.csv` through `motion_seg08.csv` and writes
prediction CSVs and `metrics.csv` to a new output directory. PPO loads its
network and remaining tracking settings from the checkpoint.

To inspect a runtime's native CLI:

```bash
python scripts/run.py vessel evaluate --help
python scripts/run.py paper train --help
```

## Tests

```bash
python scripts/run.py vessel test -q
python scripts/run.py paper test -q
python -m unittest discover -s baselines/grumt -p test_native.py
python -m unittest discover -s tests
```

The paper suite includes five tests requiring the training CSV and initialization
checkpoint listed in [Data and weights](docs/assets.md). Set
`TRACKING_TEST_DATA` and `TRACKING_TEST_CHECKPOINT` to run them; without those
files, these five tests are skipped.

## Data, Weights and Attribution

[Data and weights](docs/assets.md) lists public data sources, required file paths,
SHA-256 verification, and the availability of experiment-specific assets.
[Third-party notices](THIRD_PARTY_NOTICES.md) identify external methods.

Stress/PALA and vessel experiments use their respective
[evaluation protocols](docs/protocols.md). Vessel association J is
`TP_edge / (TP_edge + FP_edge + FN_edge)`.

## Citation

See [Citation](CITATION.md). Record the Git commit or release tag used in your
experiments.

## License

The original code in this repository is distributed under the
[MIT License](LICENSE), copyright 2026 Yang Fan. External datasets and
third-party source files retain their own terms; see
[Third-party notices](THIRD_PARTY_NOTICES.md).
