# Source Map

| Public component | Retained source |
|---|---|
| `engines/initialization` | Initialization snapshot from the October 18 ten-seed delivery |
| `engines/paper` | Continuation runtime retained with the November 11 optional-rejection experiment |
| `engines/vessel` | Working tracker used by the vessel inference runner |
| `experiments` | Architecture construction, checkpoint checks and reward helpers |
| `baselines/grumt` | Paper-guided online tracker and feature conversion |
| `scripts/score_vessel.py` | One-to-one vessel scoring implementation |
| `scripts/generate_stress_v2.py` | Retained stress perturbation generator |

Public launchers accept data, checkpoint and output paths as arguments.
`scripts/train_model.py` selects the initialization or continuation runtime;
`scripts/run.py` exposes each runtime's evaluation and scoring commands.
Tests use environment variables for external integration assets.

`experiments/` contains helpers used by these launchers.
See [experiment commands](reproduction.md) for training and evaluation.

## Runtime Differences

Each runtime implements the corresponding stage of the manuscript experiments.

| Behavior | Vessel inference runtime | Paper continuation runtime |
|---|---|---|
| Network construction | Direct `PPONetwork` construction | Optional architecture factory and structure checks for ablations |
| Status inputs | No versioned status schema | Explicit legacy and confirmed-status schemas, checked against checkpoint metadata |
| Recurrent training | Wrapper does not forward an incoming hidden state to `evaluate_actions` | Wrapper accepts and forwards the incoming hidden state |
| Training records after arbitration | Recomputes the probability of a fallback action | Preserves sampled policy action, log probability and value; records the executed outcome separately |
| Rollout collection | Original collection path | Optional terminated-track recovery and successor-value window accounting |
| Optional rejection | No dedicated rejection-ablation mask | Can disable voluntary rejection when candidates exist |

Initialization retains fallback probability recomputation. Continuation records
the sampled action and its log probability separately from the executed outcome.
Select the runtime and checkpoint together as specified in the experiment
commands.
