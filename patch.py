"""Differentiable, pixel-space CIFAR-10 patch masks and overlays.

No model, normalization, attack loss, optimizer, rotation, or scaling is used.
Coordinates are integer (top, left) positions of the S x S patch bounding box.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor
import torch.nn.functional as F

PATCH_SIZES = (3, 5, 7, 16)
MASK_SHAPES = ("square", "circular")


def _integer(value: int, name: str, minimum: int = 1) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")


def _size(size: int) -> None:
    _integer(size, "size")
    if size not in PATCH_SIZES:
        raise ValueError(f"size must be one of {PATCH_SIZES}")


def make_patch_mask(size: int, shape: str = "square", *, device=None) -> Tensor:
    """Return a binary bool mask [1,S,S] on the requested device.

    Circular masks use pixel centers: center=(S-1)/2, radius=(S-1)/2,
    with the boundary included. Thus S=3 is a five-pixel cross, not a square.
    No interpolation, anti-aliasing, or soft alpha blending is performed.
    """
    _size(size)
    if shape not in MASK_SHAPES:
        raise ValueError(f"shape must be one of {MASK_SHAPES}")
    if shape == "square":
        return torch.ones((1, size, size), dtype=torch.bool, device=device)
    coordinates = torch.arange(size, dtype=torch.float32, device=device)
    center = (size - 1) / 2
    distance = (coordinates[:, None] - center).square() + (coordinates[None, :] - center).square()
    return (distance <= center**2).unsqueeze(0)


def sample_patch_positions(
    batch_size: int,
    size: int,
    *,
    placement: str = "fixed",
    position: tuple[int, int] | None = None,
    seed: int | None = None,
    generator: torch.Generator | None = None,
) -> Tensor:
    """Return CPU int64 [B,2] (top,left) coordinates; every box fits 32x32.

    Fixed placement defaults to bottom-right, or accepts a shared position.
    Random placement samples each image's row/column independently and uniformly
    from 0..32-S inclusive. Repeated positions are valid independent samples.
    A seed creates a local CPU generator (no global RNG changes). Alternatively,
    pass a CPU generator to advance a reproducible stream across batches.
    """
    _integer(batch_size, "batch_size")
    _size(size)
    if placement not in ("fixed", "random"):
        raise ValueError("placement must be 'fixed' or 'random'")
    if seed is not None and generator is not None:
        raise ValueError("Pass seed or generator, not both")
    if seed is not None:
        _integer(seed, "seed", minimum=0)
        if seed >= 2**63:
            raise ValueError("seed must be smaller than 2**63")
    if generator is not None:
        if not isinstance(generator, torch.Generator) or generator.device.type != "cpu":
            raise ValueError("generator must be a CPU torch.Generator")
    limit = 32 - size
    if placement == "fixed":
        if position is None:
            position = (limit, limit)
        if not isinstance(position, (tuple, list)) or len(position) != 2:
            raise ValueError("position must be a (top, left) integer pair")
        for coordinate in position:
            _integer(coordinate, "position coordinate", minimum=0)
            if coordinate > limit:
                raise ValueError(f"Patch bounding box must fit; coordinates must be <= {limit}")
        return torch.tensor(position, dtype=torch.int64).repeat(batch_size, 1)
    if position is not None:
        raise ValueError("position cannot be used with random placement")
    if seed is not None:
        generator = torch.Generator(device="cpu").manual_seed(seed)
    return torch.randint(limit + 1, (batch_size, 2), generator=generator, device="cpu")


@dataclass(frozen=True)
class OverlayResult:
    """images: patched tensor; mask: bool [B,1,32,32]; positions: CPU [B,2]."""

    images: Tensor
    mask: Tensor
    positions: Tensor


def _pixels(value: Tensor, name: str) -> None:
    if not isinstance(value, Tensor) or not value.is_floating_point():
        raise ValueError(f"{name} must be a floating-point tensor")
    if not bool(torch.isfinite(value).all()) or not bool(((value >= 0) & (value <= 1)).all()):
        raise ValueError(f"{name} must contain finite pixel values in [0,1]")


def overlay_patch(
    images: Tensor,
    patch: Tensor,
    *,
    shape: str = "square",
    placement: str = "fixed",
    position: tuple[int, int] | None = None,
    seed: int | None = None,
    generator: torch.Generator | None = None,
) -> OverlayResult:
    """Overlay raw [0,1] patches on raw [B,3,32,32] images, with metadata.

    Patch shapes: shared [3,S,S] / [1,3,S,S], or independent [B,3,S,S].
    Patch and images must share dtype/device. S must be 3,5,7,16. The returned
    images preserve input shape/dtype/device; neither input is modified.
    bool masks and integer placements are constants. Padding, expansion,
    stacking, and torch.where retain gradients to all covered patch pixels
    (and to uncovered image pixels). No clamping or gradient-breaking copy is
    used. Normalize the output with dataset.normalize_for_classifier afterward.
    """
    _pixels(images, "images")
    if images.ndim != 4 or images.shape[0] < 1 or tuple(images.shape[1:]) != (3, 32, 32):
        raise ValueError("images must have nonempty shape [B,3,32,32]")
    _pixels(patch, "patch")
    if patch.device != images.device or patch.dtype != images.dtype:
        raise ValueError("patch and images must have the same dtype and device")
    if patch.ndim == 3:
        patch_batch = patch.unsqueeze(0)
    elif patch.ndim == 4:
        patch_batch = patch
    else:
        raise ValueError("patch must have shape [3,S,S], [1,3,S,S], or [B,3,S,S]")
    batch = images.shape[0]
    if patch_batch.shape[0] not in (1, batch) or patch_batch.shape[1] != 3:
        raise ValueError("patch must have 3 channels and batch dimension 1 or B")
    size = patch_batch.shape[-1]
    _size(size)
    if patch_batch.shape[-2] != size:
        raise ValueError("patch must have a square S x S bounding box")
    local_mask = make_patch_mask(size, shape, device=images.device)
    positions = sample_patch_positions(batch, size, placement=placement, position=position,
                                       seed=seed, generator=generator)
    patch_batch = patch_batch.expand(batch, -1, -1, -1)
    masks, canvases = [], []
    for index, (top, left) in enumerate(positions.tolist()):
        padding = (left, 32 - size - left, top, 32 - size - top)
        masks.append(F.pad(local_mask, padding, value=False))
        canvases.append(F.pad(patch_batch[index], padding))
    full_mask = torch.stack(masks)
    canvas = torch.stack(canvases)
    return OverlayResult(torch.where(full_mask, canvas, images), full_mask, positions)


def apply_patch(images: Tensor, patch: Tensor, **kwargs) -> Tensor:
    """Tensor-only convenience wrapper for overlay_patch; gradients are retained."""
    return overlay_patch(images, patch, **kwargs).images


__all__ = ["PATCH_SIZES", "MASK_SHAPES", "OverlayResult", "make_patch_mask",
           "sample_patch_positions", "overlay_patch", "apply_patch"]
