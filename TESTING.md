# Verification record

Appendable RoPE was verified on Windows with Python 3.13, PyTorch 2.10.0+cpu, and torchvision 0.25.0+cpu.

`python -m pytest -q` with `DINO_REPO` set to the official upstream checkout, `DINO_WEIGHTS` set to the local ViT-B/16 LVD-1689M weights, and `DINO_ARCH=dinov3_vitb16` passed all 16 tests. Upstream torchmetrics emitted two deprecation warnings.

The official model test verified prefix feature invariance when a second image was appended vertically. The small CPU fixture exercised training, resume, and checkpoint reload in both positional modes. Full COCO training, CUDA, and distributed execution were outside this verification run.

After adding CSD-C, the same official-model configuration passed all 19 tests, with the same two upstream warnings. Separate CPU smoke runs used the official ViT-B/16 checkpoint and synthetic 224 × 224 images. Both the two-crop and eight-crop runs completed one optimizer update, reported stacked and single-crop validation, and wrote checkpoints.
