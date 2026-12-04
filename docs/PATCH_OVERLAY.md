# Member 3: Patch Mask & Overlay

`patch.py` implements hard pixel-space replacement only. It does not load models,
normalize data, define attack losses, update patches, rotate/scale images, or
evaluate transferability. Existing preprocessing and pretrained models are reused
without modification.

## Interface

- `make_patch_mask(size, shape="square", device=None)`: bool `[1,S,S]` mask.
- `sample_patch_positions(batch_size, size, placement="fixed", ...)`: CPU int64
  `[B,2]` bounding-box coordinates in `(top, left)` order.
- `overlay_patch(images, patch, ...)`: `OverlayResult` containing `.images`,
  `.mask` (bool `[B,1,32,32]` on the image device), and `.positions`.
- `apply_patch(images, patch, ...)`: convenience wrapper returning only the
  patched image tensor, with the same options as `overlay_patch`.

Images must be floating-point `[B,3,32,32]` tensors with finite pixels in `[0,1]`.
Patch sizes are **3, 5, 7, 16**. A shared patch has shape `[3,S,S]` or `[1,3,S,S]`;
independent patch values can use `[B,3,S,S]`. Patch dtype/device must match images;
invalid inputs raise `ValueError` rather than being silently cast or clamped.
Outputs preserve image shape, dtype, and device. Neither input is modified.

## Masks and Placement

`shape="square"` covers the entire S×S box. `shape="circular"` includes pixel
centers whose squared distance from `((S-1)/2, (S-1)/2)` is at most
`((S-1)/2)**2`. This discrete rule is symmetric for both odd and even sizes and
includes the boundary; a size-3 circle is a five-pixel cross. Masks are binary,
not anti-aliased or blended. Circular-mask corners stay identical to the image.

`placement="fixed"` defaults to bottom-right `(32-S, 32-S)` or accepts an explicit
`position=(top, left)` shared by the batch. All four image corners are supported.
`placement="random"` samples each image's top/left coordinates independently,
uniformly from `0` through `32-S` inclusive. The entire bounding box stays inside
the image. Independent samples can legitimately coincide; positions are not
forced to be unique.

Pass `seed=661` for a locally seeded CPU generator, without changing global RNG
state. Repeating the same seed gives the same positions; positions are also
independent of the image device. For a reproducible stream across batches, pass
`generator=torch.Generator(device="cpu").manual_seed(661)` and reuse it. Do not
pass both `seed` and `generator`. Fixed placement does not consume random state.
For random placement, omit `position`.

## Dataset Integration and Gradients

Run from the repository root:

```python
import torch
from dataset import create_dataloaders, normalize_for_classifier
from patch import overlay_patch, apply_patch

loaders = create_dataloaders(data_dir="./data", batch_size=128, download=False)
images, labels = next(iter(loaders.patch_optimization))  # [0,1], not normalized
patch = torch.full((3, 7, 7), 0.5, device=images.device,
                   dtype=images.dtype, requires_grad=True)

result = overlay_patch(images, patch, shape="circular", placement="random", seed=661)
model_inputs = normalize_for_classifier(result.images)
# logits = frozen_model(model_inputs)  # eval mode, parameters frozen
# Input/patch-gradient forwards must NOT use no_grad() or inference_mode().

# Tensor-only fixed-placement alternative:
patched = apply_patch(images, patch, shape="square", position=(0, 25))
```

The order is **raw `[0,1]` image → overlay → existing normalization → classifier**.
Normalization remains mean `(0.4914, 0.4822, 0.4465)` and std
`(0.2471, 0.2435, 0.2616)`. Never pass already-normalized `classifier_train`
batches into this overlay module.

Functional padding, expansion, stacking, and `torch.where` preserve autograd.
Covered patch pixels receive gradients; circular corners outside the mask have
zero gradient. A shared patch accumulates contributions from all batch images.
Uncovered image pixels retain both their exact values and their input gradients.
There is no detach, in-place image update, patch clipping, or optimizer here.

## Validation

Use the existing project environment, run from the repository root:

```bash
# Full unit suite + actual CIFAR-10 patch_optimization batch + labeled PNGs.
.venv/bin/python test_patch.py --batch-size 128 --seed 661

# Retest in a separate directory to preserve recorded artifacts.
.venv/bin/python test_patch.py --batch-size 128 --seed 661 --output-dir outputs/patch_overlay_retest

# Unit-only checks need no dataset; the report explicitly marks integration NOT_RUN.
.venv/bin/python test_patch.py --unit-only --output-dir outputs/patch_overlay_unit_only
```

Tests cover all 16 size/shape/placement combinations, exact inside replacement
and outside preservation, four corners, batches 1/2/128, shared/per-image patch
values, independent random positions, seeds/generator streams, non-contiguous
tensors, float16/bfloat16/float32/float64, invalid inputs, finite analytical
patch/image gradients, finite-difference gradcheck, and gradients through the
existing normalization. A CUDA check runs only if CUDA is available; otherwise
it is explicitly skipped. The full integration checks a real batch, not the
whole training or test set, and never downloads data or weights.

Recorded results will be stored in
[`outputs/patch_overlay_validation.json`](../outputs/patch_overlay_validation.json)
and [`outputs/patch_overlay_validation.log`](../outputs/patch_overlay_validation.log).
The JSON records environment, timestamp, code hashes, seed, batch identity,
positions, and per-combination outcomes.

Visualizations use the same eight labeled CIFAR-10 images and the same untrained
size-16 checkerboard patch at bottom-right; no visualized patch was optimized:

- `outputs/patch_overlay_original.png`
- `outputs/patch_overlay_square.png`
- `outputs/patch_overlay_circular.png`
- `outputs/patch_overlay_comparison.png` (three-row comparison)
