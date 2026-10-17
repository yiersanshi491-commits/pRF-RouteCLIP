# Reproduction commands

The examples below use a Bash-compatible shell. Set external paths first;
PowerShell users can pass their corresponding paths directly as arguments.
Run commands from this repository after installing dependencies.

```bash
PR_WORKSPACE=/path/to/research-data
PR_OUTPUT="$PR_WORKSPACE/clip2brain_results"
PR_THINGS="$PR_WORKSPACE/things-fmri1-ds004192"
PR_CAFFE_RUNTIME=/path/to/bvlc-caffenet
```

## Main Algonauts/NSD protocol

```bash
python reproduce_algonauts.py audit --workspace "$PR_WORKSPACE"
for subject in 1 2 3 4 5 6 7 8; do
  python prepare_nsd_prf.py --workspace "$PR_WORKSPACE" --subject "$subject"
done
python prepare_algonauts_features.py --workspace "$PR_WORKSPACE" --output-dir "$PR_OUTPUT" --subjects 1 2 3 4 5 6 7 8
for subject in 1 2 3 4 5 6 7 8; do
  python reproduce_benchmark_v2_prf.py fixed --workspace "$PR_WORKSPACE" --output-dir "$PR_OUTPUT" --subject "$subject"
  python reproduce_benchmark_v2_prf.py adaptive --workspace "$PR_WORKSPACE" --output-dir "$PR_OUTPUT" --subject "$subject"
  python reproduce_benchmark_v2_prf.py generic --workspace "$PR_WORKSPACE" --output-dir "$PR_OUTPUT" --subject "$subject"
  for control in unstructured uniform shuffled; do
    python reproduce_benchmark_v2_controls.py "$control" --workspace "$PR_WORKSPACE" --output-dir "$PR_OUTPUT" --subject "$subject"
  done
done
```

The preparation helper extracts frozen multilayer/global features, caches raw
patch tokens, and fits benchmark-v2 whitened PCA using only the ordered outer
training rows. It does not run the legacy split-specific PCA fitting pipeline.

Main routing is performed inside the outer training partition. The router's
fit and validation rows are disjoint, and held-out rows are excluded. Candidate
centers and the common width are fixed before response fitting. Default seeds
are 42. Keep the formal split and dimensionality settings when comparing models.

Run the source-equivalent global-feature baselines separately:

```bash
python reproduce_clip2brain_source.py run --workspace "$PR_WORKSPACE" --output-dir "$PR_OUTPUT" --subjects 1 2 3 4 5 6 7 8 --model ViT-B/32 --solver equivalent
python reproduce_clip2brain_source.py run --workspace "$PR_WORKSPACE" --output-dir "$PR_OUTPUT" --subjects 1 2 3 4 5 6 7 8 --model RN50 --solver equivalent
python reproduce_benchmark_v2_external.py run --workspace "$PR_WORKSPACE" --output-dir "$PR_OUTPUT" --subjects 1 2 3 4 5 6 7 8 --model imagenet_resnet50
python reproduce_benchmark_v2_external.py run --workspace "$PR_WORKSPACE" --output-dir "$PR_OUTPUT" --subjects 1 2 3 4 5 6 7 8 --model dinov2_vits14
```

ROI/statistical summaries and RSA recovery depend on the completed prediction
artifacts. Use each analysis script's `--help` to choose the completed model
slugs and output directories. The source paths are retained to keep experiment
artifacts compatible; no result caches are included in this release.

## Matched CaffeNet comparison

The activation cache is shared by both models. Prepare external fwRF sources
and CaffeNet weights as described in DATA_LAYOUT.md. For one participant:

```bash
python run_benchmark_v2_fwrf_full.py --workspace "$PR_WORKSPACE" --subject 1 --caffe-runtime-dir "$PR_CAFFE_RUNTIME"
python run_benchmark_v2_caffenet_joint_prf.py --workspace "$PR_WORKSPACE" --subject 1 --caffe-runtime-dir "$PR_CAFFE_RUNTIME"
```

Repeat with the intended participants. Canonical and joint-pRF output roots
are separate and derived from `--workspace` by default. `--max-candidates`
and `--max-vertices` produce diagnostic runs; reduced runs are not the formal
matched experiment. Timing excludes shared activation extraction; memory and
batching settings must be reported when comparing runtimes.

## THINGS-fMRI1 principal and repeat-response evaluations

```bash
for subject in sub-01 sub-02 sub-03; do
  python things_fmri1_benchmark.py run --data-root "$PR_THINGS" --output-dir "$PR_OUTPUT" --subject "$subject"
  python things_fmri1_repeat_test.py run --data-root "$PR_THINGS" --output-dir "$PR_OUTPUT" --subject "$subject"
  python analyze_things_fmri1_reliability.py --output-dir "$PR_OUTPUT" --subject "$subject"
done
```

The repeat-response workflow reuses the frozen principal model and changes the
evaluation responses. Follow the script's verification commands to confirm
image and response alignment. With three participants, inference must preserve
the small participant-level sample size.

## Validation

```bash
python -m pytest -q
```

These are synthetic/unit tests, not a replacement for a full data/compute run.
The source release does not certify that a fresh installation reproduces every
reported number without obtaining the required datasets and model resources.
