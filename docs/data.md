# Data Format

See [Data and weights](assets.md) for acquisition links, expected file paths,
and SHA-256 checks.

Input CSV files have no header and contain nine columns:

```text
frame,track_id,x,z,v,pha,w,a,label
```

`frame` and `track_id` are integers. `x` and `z` are planar coordinates.
The next four fields retain the historical detection feature schema.
`label=1` denotes a valid reference detection and `label=0` denotes a false
detection. In label-blind tracking, reference identity and validity labels are
hidden from policy observations. Training supervision and evaluation may use
the reference labels.

Prediction CSVs have a header and include `frame`, `trackID` (or `pred_id`),
`x` and `z`. The vessel scorer supports the historical prediction column names.

## Dataset Groups

- **PALA:** obtain upstream acquisitions from
  [OPULM PALA v1.1](https://doi.org/10.5281/zenodo.4343435) and processing tools
  from [PALA](https://github.com/AChavignon/PALA). The processed tracking CSVs
  are separate experiment assets. Use the manuscript's train/validation/test split.
- **Synthetic stress:** `scripts/generate_stress_v2.py` applies perturbations to
  supplied train, validation and test trajectory files. It writes separate
  difficulty folders and an audit CSV. Its random seed and input bytes determine
  the generated data.
- **Vessel trajectories (Scene04):** the experiment uses eight consecutive
  1,000-frame segments. The immediate source is a supplied motion-affected
  trajectory CSV. Its upstream public archive and redistribution terms remain
  unconfirmed.

Scene04 coordinates are centered and uniformly scaled so that the mean of eight
segment-wise median same-identity consecutive displacements is 3.27 data units.
This benchmark construction uses reference identities. It is distinct from the
coordinate normalization applied inside GRU-MT.

## Perturbation Reference

For the vessel experiment, the scoring reference contains retained label-1 rows
after perturbation. Observations removed by the generator are not counted as
reference false negatives. Single-frame valid distractors enter point scoring,
but do not create same-identity consecutive-frame edges. Injected label-0 points
are excluded from the reference.

The generator can be exercised on the synthetic example:

```bash
python scripts/generate_stress_v2.py --train-data outputs/example/motion_seg01.csv --val-data outputs/example/motion_seg01.csv --test-data outputs/example/motion_seg01.csv --out-dir outputs/example_stress
```

Reusing the same toy file in this command is only an installation check.
Research experiments require disjoint training, validation and test splits.
