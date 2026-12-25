# Third-party notices

The MIT license in the repository root covers the original MPG/FA-GBTD code
and documentation.  Third-party components retain their own licenses and
must be redistributed with their notices.

## MiTA-DeiT training/evaluation code

- Path: `experiments/m2_cifar100/vendor/MiTA-DeiT/`
- Also vendored attention files: `src/mpg/models/mita_attention.py`,
  `src/mpg/models/mixed_attention.py` (MiTA/MoBA attention, with a
  pure-PyTorch fallback added).
- Source: https://github.com/QishuaiWen/MiTA (MiTA-DeiT)
- MiTA license: MIT; see `third_party/MiTA_LICENSE`
- Base code: DeiT, https://github.com/facebookresearch/deit
- DeiT license: Apache License 2.0; see `third_party/DeiT_LICENSE`
- This checkout vendors a modified copy of the MiTA-DeiT code; retain the
  upstream copyright and license notices when redistributing.  The
  repository-root MIT license does not override the Apache-2.0 terms of the
  DeiT-derived portions.

## Qwen3.5 visual tower

- Path: `src/mpg/models/qwen_vision.py`
- Source: Qwen3.5 vision encoder design and the HuggingFace Transformers
  Qwen3.5/vision helper implementations.
- Qwen license: Apache License 2.0; see `third_party/Qwen3.5_LICENSE`.
- The module is a standalone PyTorch adaptation of the vision encoder
  architecture (no HuggingFace runtime dependency).
