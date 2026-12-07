# Validation

## Release Verification: December 7, 2026

- Nine public-interface/asset checks and six GRU-MT tests passed.
- Both inference weights extracted from the release ZIP passed the asset
  manifest SHA-256 checks.
- Both exported checkpoints loaded and completed CPU inference and scoring on
  the 24-frame generated example. GRU-MT used the external authors' network
  definition. These are installation checks, not manuscript endpoint results.
- The source archive was checked for Python syntax, relative documentation
  links, common credential patterns, and byte agreement with the source files.
- Original repository code is released under MIT, copyright 2026 Yang Fan.

## Comment and Documentation Check: November 24, 2026

- All 106 Python files match the pre-edit executable AST after excluding
  docstrings. Optimized bytecode and constants also match.
- Nine public-interface/asset tests and six GRU-MT tests passed locally using
  `unittest`.
- Relative documentation links, whitespace checks and source ZIP contents passed.

This pass changes comments, docstrings and documentation. It includes no
training or dataset inference runs.

## Release Packaging Check: November 24, 2026

- 15 self-contained checks passed: nine public-interface/asset checks and six
  GRU-MT tracker checks.
- Both prepared inference weight files passed SHA-256 checks.
- All 90 model state tensors match the original PPO and GRU-MT checkpoints.
  Required PPO inference configuration is preserved; the unused local registry
  path is cleared.
- All 104 retained Python source files have unchanged executable syntax trees.
  Two workspace-dependent batch drivers were excluded from the public source.
- Relative documentation links and source archive integrity were checked.

The new checks ran locally and exercised packaging utilities and unit tests.
The inference weight exports had not received a new inference run at that
date; the December 7 check above tests the packaged weights locally.
The retained-data evaluation below describes the original checkpoint files.

## Source Preparation

Checked on November 18, 2026, on Windows using Python 3.10.19,
PyTorch 2.10.0.dev20251021+cu128, NumPy 2.2.6, pandas 2.3.3, SciPy 1.15.3
and pytest 8.4.2. The checks used CPU execution.

| Check | Result |
|---|---|
| Vessel runtime tests | 54 passed |
| Paper runtime tests | 38 passed; 0 skipped after recovering the original assets and updating two stale test contracts |
| GRU-MT tracker tests | 6 passed |
| Public scoring and rejection tests | 4 passed |
| Hungarian and nearest-neighbor example | 96 valid points, 92 correct edges, no false positives or missed points |
| Retained PPO checkpoint | Loaded and inferred on the 24-frame synthetic example |
| Retained GRU-MT checkpoint with external network source | Loaded and inferred on the same example |
| Initialization launcher | One 8-frame episode, validation and checkpoint export completed |
| PPO continuation launcher | One 8-frame episode; 27 transitions consumed, 4 optimizer steps |
| Stress generator | Generated three settings for each of three toy splits |

The initialization smoke run is shorter than its update interval and therefore
checks setup, rollout and checkpoint export, not supervised convergence. The
continuation smoke run checks actual gradient updates and teacher loading.

The five asset-dependent paper-runtime checks use the original hard training
CSV and seed-0 initialization checkpoint. The CSV was already retained locally;
the checkpoint was recovered from the experiment server. Both local files were
verified against server SHA-256 hashes:

| Asset | SHA-256 |
|---|---|
| Training CSV | `ef77279bbfa0d6a1960026d67ce093abf275408fb23d936d438a6d034010fe76` |
| Initialization checkpoint | `502d6eec95c572d4c7211bef7d496aef67e31c26780908138cec4c036b8b47f8` |

The checkpoint also loaded with `strict=True`, with no missing or unexpected
keys. These files are not bundled. Set `TRACKING_TEST_DATA` to the directory
containing `train_tracks.csv` and `TRACKING_TEST_CHECKPOINT` to the checkpoint
file before running `python -m pytest tests -q` in `engines/paper`, with that
engine and `experiments` on `PYTHONPATH`.

The paper tests cover policy/execution separation: fallback occurs while
recorded policy actions, log probabilities and values retain the original
sampled outputs. Execution metadata is stored separately. Both hidden-state
flag settings are covered.

Tests still emit NumPy private-namespace deprecation warnings in some suites
and a tensor-to-scalar warning in an archived assertion.

No full retraining was performed during source preparation.

## Retained-Data Verification on L20

On November 18, 2026, an isolated copy of the public source was checked on
Linux with Python 3.10.20, PyTorch 2.5.1+cu124, NumPy 2.2.6, pandas 2.3.3 and
SciPy 1.15.3. Source files and transferred data/weights were SHA-256 verified
before running inference.

| Check | Result |
|---|---|
| Hard vessel: four methods, eight complete segments each | All 32 prediction files match retained frame/identity/coordinate values; all point and edge counts match |
| Hard vessel PPO IDSW | 19,904 from both archived prediction rescoring and new inference |
| PALA PPO seed 3, first complete 1,000-frame test segment | All 21 recorded metrics match exactly |
| PALA GRU-MT seed 2, same segment | Point FP decreases by 1; edge TP increases by 1 and FN decreases by 1; point FN and IDSW unchanged |
| Original GRU-MT entry point versus public wrapper on L20 | Exact prediction agreement; historical segment discrepancy remains |

The main batch completed 41 inference/scoring jobs without a failed process.
Supplemental GRU-MT checks separately compared CPU/CUDA execution, CSV loading
and the original archived experiment entry point. The archived training and
tracking algorithms were not changed.

All 102 tests also passed on L20: vessel 54, paper 38, GRU-MT 6 and public
interfaces 4, with no skipped tests. The paper suite used the retained hard
training CSV and initialization checkpoint identified above. Since the server
environment did not contain pytest, testing used an isolated virtual environment
with access to the existing scientific libraries and pytest 8.4.2 installed
locally to that environment.

See `reproduction.md` and `reproduction_results.json` for commands, hashes and
counts. The full ten-seed PALA table, component training and Clean/Mild/Medium
vessel rows were outside this inference verification.
