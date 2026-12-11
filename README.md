# CSD / COCO

**Causal Semantic Distillation of DINOv3** — a minimal research repository for converting a pretrained bidirectional vision transformer into a causal, next-semantic-embedding predictor.

```text
                         same transformed COCO image
                              /                 \
           frozen DINOv3 teacher           trainable DINOv3 student
             full attention                    causal attention
                      |                            |
            y1  y2  y3 ... yN              h1  h2  h3 ... hN
                      \                           /
                    cosine(h[:, :-1], y[:, 1:])
```

The student is initialized from the teacher. All pretrained parameter names and shapes are preserved. No predictor, LoRA, EMA, new token, reconstruction head, or auxiliary training objective is used. The default student changes the attention mask and trains with shifted semantic cosine similarity. This is a **proposed NEPA-inspired distillation variant**, not an official NEPA implementation or a validated published conversion.

## 1. Setup

Python 3.10+, PyTorch 2.4+ with a matching torchvision installation. Linux/WSL2 recommended for multi-GPU. CUDA is recommended for COCO-scale training. Install the appropriate PyTorch build from https://pytorch.org/get-started/locally/ first.

```bash
python -m venv .venv
source .venv/bin/activate
# Install your matching CUDA PyTorch and torchvision first, then:
pip install -e '.[dev]'
mkdir -p third_party weights
# Use a trusted upstream checkout; record its exact revision for reproducibility.
git clone https://github.com/facebookresearch/dinov3.git third_party/dinov3
git -C third_party/dinov3 rev-parse HEAD
```

Request/download official ViT-S/16 LVD-1689M pretrained weights from [Meta's DINOv3 repository](https://github.com/facebookresearch/dinov3). Place the `.pth` file under `weights/` or use its actual path. The official model and weights are **not bundled** and are subject to Meta's DINOv3 license and access terms. The local Torch Hub checkout is executable Python; use the trusted official source only.

```bash
export DINO_REPO=third_party/dinov3
export DINO_WEIGHTS=weights/YOUR_DOWNLOADED_DINOV3_VITS16_WEIGHTS.pth
# Replace DINO_WEIGHTS above with the real filename you downloaded.
export COCO=data/coco
```

The attention adapter targets the Meta `SelfAttention.compute_attention(qkv, attn_bias=None, rope=None)` API (not the Hugging Face Transformers implementation). Both the single-image and upstream list attention paths use this function. Other architectures or future API changes require verification. The upstream Git revision is not pinned by this archive; record and reuse your tested revision. The runtime performs a causal perturbation test before training.

## 2. Download COCO 2017

```bash
python scripts/download_coco.py --root "$COCO"
# Optional: annotations for the frozen semantic probe
python scripts/download_coco.py --root "$COCO" --annotations
```

The helper uses curl (resumable download) and Python ZIP extraction. It keeps the downloaded archives, so allow roughly 40–50 GB of disk space for archives plus extracted data. Alternatively download manually from https://cocodataset.org/#download.

```text
data/coco/
  train2017/                # 118,287 images
  val2017/                  # 5,000 images
  annotations/              # optional for training; required for probe
    instances_train2017.json
    instances_val2017.json
```

Distillation requires no labels or annotation files. Random resized crop and horizontal flip are applied once per training image; the exact same tensor is supplied to teacher and student. Validation uses deterministic resize/center crop. ImageNet normalization is used for the web-pretrained backbone.

## 3. Quick smoke run (real weights + small COCO subset)

```bash
python -m csd.train \
  --repo "$DINO_REPO" --weights "$DINO_WEIGHTS" --coco "$COCO" \
  --output runs/smoke --epochs 1 --batch-size 4 --workers 0 \
  --train-limit 32 --val-limit 8 --log-every 1 --warmup 0
```

Before training, the program changes future input patches and confirms that the earlier student outputs do not change. It also measures the mask-only validation baseline at epoch 0. `--train-limit`/`--val-limit` select a sorted subset for debugging only.

## 4. Full training

```bash
python -m csd.train \
  --repo "$DINO_REPO" --weights "$DINO_WEIGHTS" --coco "$COCO" \
  --arch dinov3_vits16 --output runs/csd-s16 \
  --size 224 --epochs 10 --batch-size 32 --accum 2 --workers 8 \
  --lr 1e-5 --min-lr 1e-6 --warmup 500 --amp auto
```

Defaults are initial research settings, not tuned hyperparameters. Full fine-tuning of the student, frozen teacher; AdamW, cosine learning rate, gradient clipping, AMP, optional gradient accumulation. `auto` selects BF16 if supported, otherwise FP16 with GradScaler on CUDA, or FP32 on CPU. The loss is computed in FP32. Training drops incomplete per-rank batches; validation covers all selected images. Effective batch = per-device batch × GPU count × accumulation (except a shorter final accumulation group). Try a smaller per-device batch if memory is limited. No KV caching is implemented: all patch predictions are computed in parallel.

Multi-GPU (DDP via torchrun; example for two GPUs):

```bash
torchrun --standalone --nproc-per-node=2 -m csd.train \
  --repo "$DINO_REPO" --weights "$DINO_WEIGHTS" --coco "$COCO" \
  --output runs/csd-ddp --epochs 10 --batch-size 32 --accum 2 --workers 4
```

Each rank holds a complete teacher and student. This implementation does not shard model weights. DDP validation uses non-overlapping subsets and reduces metrics. DDP and CUDA paths have not been executed in the creation environment.

## 5. Resume and outputs

```text
runs/csd-s16/
  config.json       # arguments and resolved execution settings
  metrics.jsonl     # epoch 0 baseline and per-epoch training/validation metrics
  last.pt           # student + optimizer + scaler + progress + config
  best.pt           # student-only training state selected by validation next_cos
```

Re-run the **same** training command, adding `--resume runs/csd-s16/last.pt`. The schedule horizon (`--epochs`), effective batch layout and other relevant hyperparameters must match. Reuse the same teacher weights, data, software and GPU configuration. The teacher is loaded from the original external checkpoint each time. Checkpoints are atomic and written at completed epoch boundaries; an interrupted epoch is replayed, not resumed mid-batch. Epoch-specific seeds restore the sampler/augmentation stream with unchanged worker settings; bitwise determinism across hardware and kernels is not promised. `step` counts attempted optimizer update groups (FP16 overflow can skip an actual update). Do not share output paths between simultaneous runs. Metrics logs are append-only and can contain duplicates if manually resuming from an older checkpoint.

Metrics (higher is better for cosine values):

- `next_cos`: cosine of causal student patch i versus bidirectional teacher patch i+1 (primary objective).
- `same_cos`: cosine of same-position student/teacher representations (diagnostic, not a retention guarantee).
- `teacher_neighbor_cos`: similarity of adjacent teacher embeddings, with full image context; not a causal baseline or mathematical upper bound.
- `train_next_cos`: mean training cosine (negative of optimized loss).

The best predictive checkpoint need not be the best semantic checkpoint. Inspect semantic evaluation independently.

## 6. Frozen semantic evaluation

The optional probe uses COCO image-level multi-label classification from instance annotations (80 categories on the standard split). Images are resized to a square without cropping to preserve the labeled objects. It extracts frozen mean-pooled or last-patch features, then trains only a linear BCE classifier. Metric: macro average precision across categories with positives in the validation split. This is **image-level mAP**, not COCO detection/segmentation AP. Use matching pooling, size, dataset, epochs and seed across all comparisons. For strict downstream claims, use a separate external labeled dataset not seen during distillation; the COCO validation images are already used for predictive model selection.

```bash
for MODE in original mask-only; do
  python -m csd.probe --repo "$DINO_REPO" --weights "$DINO_WEIGHTS" \
    --coco "$COCO" --mode "$MODE" --output "runs/probe-$MODE.pt"
done
python -m csd.probe --repo "$DINO_REPO" --weights "$DINO_WEIGHTS" \
  --coco "$COCO" --mode distilled --checkpoint runs/csd-s16/best.pt \
  --output runs/probe-distilled.pt
```

The original and mask-only baselines require no student checkpoint. The probe caches extracted feature matrices in CPU RAM for the duration of the command. The complete S/16 training feature matrix alone occupies ~182 MB in FP32, plus labels and overhead.

## 7. Inference (teacher-free)

```bash
python -m csd.infer --repo "$DINO_REPO" --weights "$DINO_WEIGHTS" \
  --checkpoint runs/csd-s16/best.pt --image "$COCO/val2017/000000039769.jpg" \
  --check --output runs/example-features.pt
```

The loader creates a single backbone from the original official weights (for architecture construction), reapplies the causal attention patch, then loads the distilled weights. No teacher forward is needed. The mask is Python behavior, not a tensor in `state_dict`; loading the checkpoint into unmodified DINOv3 does **not** restore causality. Output shapes for ViT-S/16 at 224 pixels: `patch_tokens` [1,196,384], `last_token` [1,384], `mean_tokens` [1,384]. The first CLS/register tokens are retained as learned prefixes, but no longer contain whole-image information. Use patch features or last patch for global aggregation.

## 8. The entire research idea

```python
teacher = load_dinov3(repo, weights, arch).eval().requires_grad_(False)
student = deepcopy(teacher).requires_grad_(True)
enable_causal_attention(student)
student.train()

with torch.no_grad():
    y = teacher.forward_features(images)["x_norm_patchtokens"]
h = student.forward_features(images)["x_norm_patchtokens"]
loss = -F.cosine_similarity(h[:, :-1].float(), y[:, 1:].float(), dim=-1).mean()
```

The model retains RoPE, QKV projection including its masked bias, CLS and storage tokens, MLP and normalization. The student uses raster-order spatial causality. `h_i` sees patch i and its predecessors, and is trained to predict teacher feature `y_(i+1)`. The last student patch does not have a next-patch training target. The bidirectional teacher sees the entire image, so its target can contain unpredictable information. This is valid as a training target but not a causal input. A high cosine alone may reflect common or locally predictable features rather than general semantic intelligence. Compare original, causal mask-only and distilled models on a held-out downstream task. No explicit semantic retention loss is used in the pure baseline.

## 9. Appendable RoPE

Add `--reference-hw 14 14` to `csd-train` to opt into fixed-reference RoPE for the causal student. The two dimensions are in patches. The teacher still uses upstream RoPE and the same shifted distillation objective. Resume with the same reference dimensions. Inference, the probe, and the viewer restore the grid from the training checkpoint's configuration.

The student generates FP32 rotary positions once per full-image forward from DINOv3's existing frequency buffer. At a fixed patch width, vertically extending the input preserves the rotary positions of its existing patches. For positional calculations on separate chunks, pass the number of preceding patch rows as `row_offset` to `csd.rope.appendable_rope`. Full-image forward still evaluates all tokens together.

## 10. Fixed-height training (CSD-C)

Use `--size 224 --reference-hw 14 14 --images-per-sequence 8` to train on stacks of eight independent COCO crops at 224 pixels wide and 1792 pixels tall. The student sees the complete stack in one causal forward with 1,568 patch tokens. The teacher processes crops independently, and the shifted loss excludes transitions between crops.

`--batch-size` counts sequences per device, while `--train-limit` and `--val-limit` count individual images. A batch size of one therefore uses eight crops per forward. Training drops incomplete batches. Validation drops the final incomplete sequence and uses the same crops in both its stacked and single-crop evaluations. `next_cos` selects `best.pt` on stacks. The `single_*` metrics report the 224 × 224 evaluation.

For continued training from CSD-B, add `--init-from runs/csd-s16-appendable/best.pt` and use a new output directory. This initializes the student weights with a fresh optimizer and learning-rate schedule. For a run starting from the official model, omit `--init-from`. To resume CSD-C, repeat its training settings and use `--resume` with its `last.pt`.

## 11. Testing

```bash
python -m pytest -q
# Real official model integration test, when weights are available:
DINO_REPO="$DINO_REPO" DINO_WEIGHTS="$DINO_WEIGHTS" \
  python -m pytest -q tests/test_real_dino.py
```

Tests cover parameter preservation, prefix invariance, teacher independence, shifted loss and stop-gradient, learning-rate schedule, AP computation and a tiny CPU training/checkpoint/resume smoke test. Appendable RoPE tests cover FP32 compatibility on square and rectangular grids, historical position invariance, and chunked positional equivalence. The real model test also compares the causal patch features before and after vertical extension. See `TESTING.md` for observed results.

## References

- DINOv3: https://github.com/facebookresearch/dinov3 and https://arxiv.org/abs/2508.10104
- DINOv3 attention API: https://github.com/facebookresearch/dinov3/blob/main/dinov3/layers/attention.py
- NEPA: https://arxiv.org/abs/2512.16922
- COCO: https://cocodataset.org/#download

External code, data, and pretrained weights retain their respective licenses and access terms. The archive includes only the experiment wrapper, not Meta source or checkpoints or COCO images.


## Used cmd
```bash
uv run python -m csd.train --repo "../dinov3" --weights "D:/data/dinov3_vits16_pretrain_lvd1689m-08c60483.pth" --coco "D:/images.cocodataset.org" --arch dinov3_vits16 --output runs/csd-s16 --size 224 --epochs 10 --batch-size 32 --accum 2 --workers 4 --lr 1e-5 --amp auto --device cuda:1

uv run python -m csd.viewer --repo "../dinov3" --weights "D:/data/dinov3_vits16_pretrain_lvd1689m-08c60483.pth" --checkpoint "runs/csd-s16/best.pt" --image "D:/images.cocodataset.org/val2017/000000000285.jpg" --arch dinov3_vits16 --size 224 --device cuda:1 --mode compare --hover
```
![alt text](DINOv3_patch_viewer.png)
