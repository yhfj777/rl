# External Methods and Assets

## GRU-MT

The baseline follows:

Yuting Zhang et al., "Efficient Microbubble Trajectory Tracking in Ultrasound
Localization Microscopy Using a Gated Recurrent Unit-Based Multitasking Temporal
Neural Network," IEEE Transactions on Ultrasonics, Ferroelectrics, and Frequency
Control, vol. 71, no. 12, pp. 1714-1734, 2024.
[DOI: 10.1109/TUFFC.2024.3424955](https://doi.org/10.1109/TUFFC.2024.3424955).

The network definition supplied with the original method is not bundled.
Pass its `net_gru.py` file to the GRU-MT runner using `--net`. The included
`native_tracker.py` is a reconstruction of the online tracking procedure,
with explicit conflict handling and track lifecycle rules; it is not presented
as the authors' complete tracking implementation.

## Data and Models

PALA source: Chavignon et al., *OPULM PALA*, version 1.1, Zenodo (2020),
[DOI: 10.5281/zenodo.4343435](https://doi.org/10.5281/zenodo.4343435).
Processing code: [AChavignon/PALA](https://github.com/AChavignon/PALA).
Follow the license and attribution terms in the upstream distributions.

PALA acquisitions, supplied Scene04 trajectories and pretrained weights are
separate assets. They are not covered by the source-code license applied to this
repository unless explicitly stated by their rights holders.

## Repository License

Original repository code is distributed under the MIT License,
copyright 2026 Yang Fan; see `LICENSE`.
External data, pretrained weights and network source retain their respective
ownership and terms. The source-code license does not relicense these assets.
