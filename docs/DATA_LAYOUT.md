# Data layout

Use an external workspace, for example `/path/to/research-data`, and an output
directory such as `/path/to/research-data/clip2brain_results`. Do not place
participant data inside the Git checkout.

```text
research-data/
  train_data/
    subj01-<release>-1-001/
      subj01/
        training_split/
          training_images/*.png
          training_fmri/lh_training_fmri.npy
          training_fmri/rh_training_fmri.npy
        test_split/test_images/*.png
  test_data/
    subj01.zip
  nsd_prf/
    subj01/processed/lh_prf_challenge.npz
    subj01/processed/rh_prf_challenge.npz
  clip2brain_results/
    features/
    encoding/
  _external/
    fwrf/
  things-fmri1-ds004192/
    dataset_description.json
    derivatives/
    sourcedata/
```

The Algonauts loader checks that test-image names match the official subject
ZIP and reads the released fMRI/noise-ceiling arrays from their official ZIP
members. Preserve the release folder structure and ZIP members; do not invent
a new file naming convention. Repeat the subject-specific structure for IDs
01 through 08. Use `python reproduce_algonauts.py audit --workspace <workspace>`
to validate the local image/response alignment.

`prepare_nsd_prf.py` downloads the NSD surface pRF/ROI resources and maps them
into the released challenge vertex order. The processed NPZ files contain
`x_degrees`, `y_degrees`, `size`, `r2`, and `visual_roi`, among other metadata.
For NSD, pRF fit R2 is expressed in percent and the eligibility threshold is
10.0. THINGS uses the fractional threshold 0.10.

THINGS preparation needs the released ICA-betas voxel response HDF5,
voxel/stimulus metadata TSVs, ROI and pRF metadata, and stimulus images.
The loaders validate the provider's `derivatives/ICA-betas/<subject>/`
layout and image/response correspondence. Preserve the provider's layout.
Follow any additional data-access terms required by the provider.

For the CaffeNet experiments, obtain the original BVLC CaffeNet deployment
definition and weights from the BVLC Caffe distribution. Place `deploy.prototxt`
and `bvlc_reference_caffenet.caffemodel` in an external runtime directory and
pass `--caffe-runtime-dir`. The weights are checked against 243862418 bytes and
MD5 `af678f0bd3cdd2437e35679d88665170`.

Clone https://github.com/styvesg/fwrf into `<workspace>/_external/fwrf` for the
canonical Gaussian-mass implementation used by the CaffeNet comparison.
No external checkout or weights are bundled here.
