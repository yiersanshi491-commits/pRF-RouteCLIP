# Third-party notices

## Clip2Brain

https://github.com/ariaaay/clip2brain

The original Clip2Brain code is copyright (c) 2023 Aria Wang and distributed
under the MIT License, reproduced verbatim in `third_party/LICENSE.clip2brain`.
`src/encodingmodel/ridge.py` and `src/encodingmodel/__init__.py` are retained
from the local upstream-derived tree. The reproduction adapters implement the
Clip2Brain protocol and identify upstream commit
`ab227bf1bca612c4860c5a27374cb7dead6e67ee` in their source.

## External software and models

- OpenAI CLIP: https://github.com/openai/CLIP
- Canonical fwRF: https://github.com/styvesg/fwrf
- BVLC CaffeNet: https://github.com/BVLC/caffe
- DINOv2: https://github.com/facebookresearch/dinov2
- Himalaya: https://github.com/gallantlab/himalaya

These projects and pretrained models retain their respective licenses. They
are obtained separately; their datasets, model weights, and full source trees
are not included in this release. `fwrf_canonical.py` is a NumPy/PyTorch
adaptation of the canonical tensor operations and loads the external official
Gaussian implementation for equivalence checks.

## Project-specific source

This private release does not assign a new open-source license to original
project-specific contributions. Upstream MIT permissions remain in effect for
the corresponding upstream code. Choose and document terms for the original
work before a future public release.
