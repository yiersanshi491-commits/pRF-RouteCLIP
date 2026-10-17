# pRF-RouteCLIP

Core research code for pRF-constrained visual cortical encoding with adaptive
spatial readout, and the matched joint-pRF CaffeNet-fwRF search experiment.

This repository is private during manuscript preparation. Its URL does not
provide access to people who have not been granted access. The manuscript,
reviewer comments, raw data, feature caches, fitted weights, and experimental
output archives are not included in this source release.

## Method implemented here

The primary CLIP branch keeps measured pRF centers, uses one median pRF width
per participant and hemisphere, and clusters normalized 7 x 7 pooling maps into
16 candidates. Fixed routing uses the measured assignment; adaptive routing
selects among the same candidates using training-only validation MSE. Frozen
CLIP features combine four 64-dimensional local summaries with a 512-dimensional
global embedding. Retinotopy constrains spatial readout before response fitting.

The separate CaffeNet experiment clusters complete pRF center-extent maps into
64 prototypes and uses size multipliers 0.5, 1, and 2, giving 192 candidates.
Its matched canonical fwRF comparison uses 2,250 candidates. CLIP and CaffeNet
are separate protocols; their absolute scores should not be pooled.

## Installation

Use Python 3.11 and an isolated environment. Install a matching PyTorch and
torchvision pair for your hardware using the official PyTorch instructions:
https://pytorch.org/get-started/locally/ . The local validation environment uses
PyTorch 2.5.1+cu121 and torchvision 0.20.1+cu121.

```bash
python -m venv .venv
# Activate the environment using the command appropriate for your shell.
python -m pip install -r requirements-dev.txt
python -m pytest -q
```

For ImageNet/DINOv2 comparisons, also install `requirements-external.txt`.
Synthetic tests require no participant data or downloaded model weights.
Actual feature extraction may download pretrained weights from their providers;
training the full experiments requires the datasets and substantial compute.

## Data and external resources

Acquire data from the original providers and follow their access and licensing
conditions. This repository does not redistribute them.

- Algonauts 2023: https://algonautsproject.com/2023/
- Natural Scenes Dataset and retinotopy: https://naturalscenesdataset.org/
- THINGS-fMRI1 / OpenNeuro ds004192: https://openneuro.org/datasets/ds004192
- Original Clip2Brain: https://github.com/ariaaay/clip2brain
- Canonical fwRF: https://github.com/styvesg/fwrf

See [data layout](docs/DATA_LAYOUT.md) before running an experiment and
[reproduction commands](docs/REPRODUCE.md) for the ordered steps. Always pass
explicit data and output paths. Keep those directories outside this checkout.

## Code map

| Purpose | Entry points |
| --- | --- |
| Retinotopy mapping | `prepare_nsd_prf.py` |
| Training-only patch PCA preparation | `prepare_algonauts_features.py`, `prepare_benchmark_v2_patch_features.py` |
| Main Fixed / Adaptive / Generic comparison | `reproduce_benchmark_v2_prf.py` |
| Local-content and alignment controls | `reproduce_benchmark_v2_controls.py` |
| Global-feature baselines | `reproduce_clip2brain_source.py`, `reproduce_benchmark_v2_external.py` |
| CaffeNet canonical / joint-pRF | `run_benchmark_v2_fwrf_full.py`, `run_benchmark_v2_caffenet_joint_prf.py` |
| ROI, RSA, and routing analysis | `summarize_benchmark_v2_roi.py`, `run_benchmark_v2_rsa.py`, `analyze_benchmark_v2_individual_routing.py` |
| THINGS principal and repeated-response evaluation | `things_fmri1_benchmark.py`, `things_fmri1_repeat_test.py`, `analyze_things_fmri1_reliability.py` |

Some supporting modules retain earlier experiments for import compatibility.
Use the benchmark-v2 commands in the reproduction guide for the primary study;
legacy fitting defaults are not substitutes for that protocol. The shared
`cneuromod_benchmark.py` module is required by the THINGS implementation.

## Attribution and validation scope

Upstream Clip2Brain ridge code and its MIT notice are retained; see
[third-party notices](THIRD_PARTY_NOTICES.md). No new open-source license is
assigned to the original project-specific work in this private release.
Data and pretrained models retain their respective terms.

The packaged source is checked with isolated synthetic tests of train/held-out
separation, routing controls, pRF banks, ridge equivalence, statistical helpers,
and THINGS metadata/reliability handling. These checks do not rerun the complete
eight-participant or external-dataset experiments.
