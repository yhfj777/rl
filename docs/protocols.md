# Experiment Protocols

## Training and Runtime Selection

Use `initialization` for supervised initialization, `paper` for PPO continuation
and optional-rejection comparisons, and `vessel` for vessel inference.
The [runtime map](source_map.md) describes their source snapshots and differences.

`configs/initialization.json`, `configs/pala_continuation.json`, and
`configs/stress_no_optional_reject.json` were extracted from saved effective
configuration records. They preserve the numerical settings and omit local
checkpoint registry paths. The original environment snapshots are incomplete;
[Environment](environment.md) lists the versions used for verification.

The main PALA comparison uses ten training seeds. The candidate representation
and rejection comparison uses five seeds. The vessel experiment uses one fixed
checkpoint per learned method across all difficulty settings:

| Method | Seed | Checkpoint SHA-256 |
|---|---:|---|
| PPO | 3 | `c35cb02091d160b5e7dc814ba0e21ad80ae1be8e0598ae9810d74eba4357c67b` |
| GRU-MT | 2 | `754a4b3f7707614ffc05020e4cc355e39ac22899320937a71c563cf8db419cf5` |

The seed-selection criterion is not recorded.

These hashes identify the original training snapshots. Prepared inference
exports have separate file hashes in `configs/assets.json`, with unchanged
model tensors and the required inference configuration. See
[Data and weights](assets.md).

## Vessel Inference

| Setting | Clean | Mild | Medium | Hard |
|---|---:|---:|---:|---:|
| Reference matching radius | 1.1 | 1.1 | 2.1 | 3.0 |
| PPO confirmed missed-frame limit | 1 | 0 | 0 | 0 |
| PPO spawn factor | 1.03 | 1.04 | 1.04 | 1.04 |

PPO uses label-blind observations, deterministic actions, confirmed output and
standard merging. The base missed-frame limits for unconfirmed single-hit and
multi-hit tracks are 1 and 8. The checkpoint disables inference physics
assistance. Candidate velocity uses local displacement.

GRU-MT uses origin `(-1283.8, -618.5)`, scale `2556.9`, gate `10`, termination
after three consecutive misses and minimum output length two. This transform
differs from its PALA training normalization.

Both geometric methods use gate `15`, maximum frame gap `1` and minimum output
length `2`. Their gate and gap were selected on the Hard evaluation inputs,
then fixed across all four settings. PPO's confirmed missed-frame limit and
spawn factor also vary by setting, as listed above.

## Evaluation

- `scripts/score_vessel.py`: frame-wise one-to-one reference assignment and
  consecutive-frame association edges; counts pooled over requested segments.
- Runtime `evaluate.py` / `evaluate_predictions_csv.py`: the metric implementation
  used for the stress/PALA tables.

Use the evaluator assigned to each experiment; the two implementations use
different matching protocols.

For vessel results, association J is `TP_edge / (TP_edge + FP_edge + FN_edge)`.
Point coverage is `TP_point / (TP_point + FN_point)`. MOTA additionally counts
point false positives and identity switches.

`run_vessel.py` checks all requested inputs and stops on inference failure.
When invoking `score_vessel.py` directly, check that every requested reference
and prediction file exists: the scorer skips missing segment pairs.

The retained server Hard PPO identity-switch count is 19,904. A previous local
rescore differed by two identity switches and two association edges; the cause
has not been resolved. On November 18, 2026, inference with this release on all
eight Hard segments reproduced the archived prediction coordinates and
identities, and both new and archived predictions scored 19,904 on L20. All
four methods matched their archived counts on that server.
See [Reproduction](reproduction.md) for the counts and verification scope.

## Experiment Commands

Run component comparisons with `scripts/train_model.py`, selecting the runtime,
architecture and configuration described in [Reproduction](reproduction.md).
Historical batch drivers that depend on the original workspace layout are
stored outside this repository.
