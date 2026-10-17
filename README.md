# pRF-RouteCLIP

Core research code for pRF-constrained visual cortical encoding with adaptive
spatial readout, and the matched joint-pRF CaffeNet-fwRF search experiment.

This repository contains the core implementation, dependency specifications,
synthetic tests, and reproduction instructions. Obtain datasets and pretrained
model weights separately from their original providers; data, feature caches,
fitted weights, and experiment outputs are not bundled here.

Start with [installation](#installation), then follow the
[data layout](docs/DATA_LAYOUT.md) and
[reproduction guide](docs/REPRODUCE.md).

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
git clone https://github.com/yiersanshi491-commits/pRF-RouteCLIP.git
cd pRF-RouteCLIP
python -m venv .venv
```

Activate the environment with `source .venv/bin/activate` on Linux/macOS, or
`.\.venv\Scripts\Activate.ps1` in Windows PowerShell. Install PyTorch and
torchvision in this environment using the official instructions above, then:

```bash
python -m pip install -r requirements-dev.txt
python -m pytest -q
python reproduce_benchmark_v2_prf.py --help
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

## Running experiments

The [reproduction guide](docs/REPRODUCE.md) gives commands in execution order:

1. Audit the Algonauts/NSD input layout and prepare measured pRF information.
2. Extract frozen CLIP features and fit PCA on the outer training rows only.
3. Fit the Fixed, Adaptive, and Generic models and their controls.
4. Run the separate CaffeNet or THINGS protocols with their required resources.
5. Analyze completed predictions using the ROI, RSA, and routing entry points.

Inspect each entry point with `--help` for its arguments. Compare models using
the same participant, split, and feature settings. See the guide for output
locations and for the distinction between diagnostic and full experiments.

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
assigned to the original project-specific work in this release.
Data and pretrained models retain their respective terms.

The packaged source is checked with isolated synthetic tests of train/held-out
separation, routing controls, pRF banks, ridge equivalence, statistical helpers,
and THINGS metadata/reliability handling. These checks do not rerun the complete
eight-participant or external-dataset experiments.
