"""Differentiable CIFAR-10 EOT sampling/rendering, without losses or training.

One call samples one independent transform per image. Reuse a CPU generator
across calls for Monte Carlo samples; expectation/loss aggregation is external.
"""

from __future__ import annotations

from dataclasses import dataclass
import math

import torch
from torch import Tensor
import torch.nn.functional as F

from patch import make_patch_mask, overlay_patch, sample_patch_positions


def _range(value, name, *, positive=False):
    if not isinstance(value, (tuple, list)) or len(value) != 2:
        raise ValueError(f"{name} must be a (minimum, maximum) pair")
    if any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) for v in value):
        raise ValueError(f"{name} must contain finite numbers")
    lo, hi = map(float, value)
    if lo > hi or (positive and lo <= 0):
        raise ValueError(f"Invalid {name}: require minimum <= maximum and positive scales")
    return lo, hi


@dataclass(frozen=True)
class EOTConfig:
    """Independently enable placement, rotation, scaling; defaults are uniform.

    position is the top-left of the safe output tile when geometry is enabled,
    not of the untransformed S x S patch. Default fixed placement is bottom-right.
    """

    random_placement: bool = True
    random_rotation: bool = True
    random_scaling: bool = True
    rotation_degrees: tuple[float, float] = (-30.0, 30.0)
    scale_range: tuple[float, float] = (0.8, 1.2)
    position: tuple[int, int] | None = None

    def __post_init__(self):
        for flag in (self.random_placement, self.random_rotation, self.random_scaling):
            if not isinstance(flag, bool):
                raise ValueError("Transformation switches must be bool")
        angles = _range(self.rotation_degrees, "rotation_degrees")
        if angles[0] < -180 or angles[1] > 180:
            raise ValueError("rotation_degrees must lie within [-180,180]")
        object.__setattr__(self, "rotation_degrees", angles)
        object.__setattr__(self, "scale_range", _range(self.scale_range, "scale_range", positive=True))
        if self.random_placement and self.position is not None:
            raise ValueError("position cannot be supplied with random_placement=True")


@dataclass(frozen=True)
class EOTParameters:
    """Replayable CPU geometry constants; positions are int64 (top,left)."""

    size: int
    angles_degrees: Tensor
    scales: Tensor
    positions: Tensor
    tile_size: int
    resample: bool


@dataclass(frozen=True)
class EOTResult:
    """Patched images, float alpha [B,1,32,32], premultiplied RGB, parameters."""

    images: Tensor
    alpha: Tensor
    patch_canvas: Tensor
    parameters: EOTParameters


def _config(config):
    if config is None:
        return EOTConfig()
    if not isinstance(config, EOTConfig):
        raise ValueError("config must be EOTConfig")
    return config


def _tile_size(size, angles, scale_max):
    # Nonzero bilinear support extends one source pixel beyond extreme pixel
    # centers: side S+1, not just S. Include all rotation extrema in the interval.
    candidates = list(angles) + [45+90*k for k in range(-2, 3) if angles[0] <= 45+90*k <= angles[1]]
    spread = max(abs(math.cos(math.radians(a))) + abs(math.sin(math.radians(a))) for a in candidates)
    extent = (size+1)*scale_max*spread
    if not math.isfinite(extent) or extent > 32:
        raise ValueError("Configured rotation/scaling support cannot fit 32x32; reduce the ranges")
    tile = math.ceil(extent - 1e-10) + 2
    tile += (tile-size) % 2  # integer-centered identity for both odd/even patches
    if tile > 32:
        raise ValueError("Configured rotation/scaling support cannot fit 32x32; reduce the ranges")
    return tile


def sample_eot_parameters(batch_size, size, *, config=None, seed=None, generator=None):
    """Sample uniform independent transforms on CPU, without a default seed.

    seed creates a local generator without changing global RNG state. A supplied
    CPU generator advances across calls. Disabled transforms consume no draws.
    """
    config = _config(config)
    # Reuse the base size/batch/seed/generator validation and placement convention.
    sample_patch_positions(batch_size, size, seed=seed, generator=generator)
    if seed is not None:
        generator = torch.Generator(device="cpu").manual_seed(seed)
    resample = config.random_rotation or config.random_scaling
    if not resample:
        positions = sample_patch_positions(batch_size, size,
            placement="random" if config.random_placement else "fixed", position=config.position,
            generator=generator)
        return EOTParameters(size, torch.zeros(batch_size, dtype=torch.float64),
                             torch.ones(batch_size, dtype=torch.float64), positions, size, False)
    angle_range = config.rotation_degrees if config.random_rotation else (0.0, 0.0)
    scale_range = config.scale_range if config.random_scaling else (1.0, 1.0)
    tile = _tile_size(size, angle_range, scale_range[1])

    def uniform(bounds):
        if bounds[0] == bounds[1]:
            return torch.full((batch_size,), bounds[0], dtype=torch.float64)
        return torch.rand(batch_size, dtype=torch.float64, generator=generator)*(bounds[1]-bounds[0])+bounds[0]

    angles, scales = uniform(angle_range), uniform(scale_range)
    if config.random_placement:
        positions = torch.randint(33-tile, (batch_size, 2), generator=generator, device="cpu")
    else:
        position = config.position if config.position is not None else (32-tile, 32-tile)
        if not isinstance(position, (tuple, list)) or len(position) != 2 or any(
                isinstance(v, bool) or not isinstance(v, int) or not 0 <= v <= 32-tile for v in position):
            raise ValueError(f"position must be a (top,left) integer pair in [0,{32-tile}]")
        positions = torch.tensor(position, dtype=torch.int64).repeat(batch_size, 1)
    return EOTParameters(size, angles, scales, positions, tile, True)


def _check_parameters(parameters, batch, size):
    if not isinstance(parameters, EOTParameters) or parameters.size != size:
        raise ValueError("parameters must be EOTParameters for this patch size")
    p = parameters
    if not isinstance(p.resample, bool) or isinstance(p.tile_size, bool) or not isinstance(p.tile_size, int) or not 1 <= p.tile_size <= 32:
        raise ValueError("Invalid resample flag/tile_size")
    for v in (p.angles_degrees, p.scales):
        if not isinstance(v, Tensor) or v.device.type != "cpu" or not v.is_floating_point() or v.shape != (batch,) or not bool(torch.isfinite(v).all()):
            raise ValueError("angles/scales must be finite CPU floating-point [B] tensors")
    if bool((p.scales <= 0).any()) or bool((p.angles_degrees.abs() > 180).any()):
        raise ValueError("Scales must be positive; angles must lie within [-180,180]")
    if not isinstance(p.positions, Tensor) or p.positions.device.type != "cpu" or p.positions.dtype != torch.int64 or p.positions.shape != (batch, 2):
        raise ValueError("positions must be a CPU int64 [B,2] tensor")
    if not bool(((p.positions >= 0) & (p.positions <= 32-p.tile_size)).all()):
        raise ValueError("Transformed tile must stay completely inside the image")
    if p.resample:
        required = _tile_size(size, (p.angles_degrees.min().item(), p.angles_degrees.max().item()), p.scales.max().item())
        if p.tile_size < required or (p.tile_size-size) % 2:
            raise ValueError("Tile is too small or has incompatible center parity")
    elif p.tile_size != size or bool((p.angles_degrees != 0).any()) or bool((p.scales != 1).any()):
        raise ValueError("No-resampling parameters must be the identity geometry")


def _base_result(base, size):
    batch = len(base.images)
    parameters = EOTParameters(size, torch.zeros(batch, dtype=torch.float64),
        torch.ones(batch, dtype=torch.float64), base.positions, size, False)
    alpha = base.mask.to(base.images.dtype)
    return EOTResult(base.images, alpha, base.images*alpha, parameters)


def render_eot(images: Tensor, patch: Tensor, parameters: EOTParameters, *, shape="square") -> EOTResult:
    """Replay sampled parameters; gradients flow to shared/per-image patch pixels.

    Bilinear sampling, zero padding, align_corners=False for BOTH grid functions.
    Warp premultiplied (patch*mask, mask) together in one four-channel sample.
    Compose RGB_warp + (1-alpha)*image: no second alpha multiplication, no black
    background from circular corners. Alpha=0 pixels are bitwise unchanged.
    Geometry parameters are sampling metadata, not learnable variables.
    """
    # Delegate all image/patch/dtype/device/shape/range checks to existing overlay.
    overlay_patch(images, patch, shape=shape, position=(0, 0))
    size, batch = patch.shape[-1], len(images)
    _check_parameters(parameters, batch, size)
    p = parameters
    patches = (patch.unsqueeze(0) if patch.ndim == 3 else patch).expand(batch, -1, -1, -1)
    if not p.resample:
        pieces = [overlay_patch(images[i:i+1], patches[i], shape=shape, position=tuple(pos))
                  for i, pos in enumerate(p.positions.tolist())]
        result = torch.cat([piece.images for piece in pieces])
        alpha = torch.cat([piece.mask for piece in pieces]).to(images.dtype)
        return EOTResult(result, alpha, result*alpha, p)
    # CPU grid_sample doesn't support half/bfloat16. Promotion remains differentiable.
    dtype = torch.float64 if images.dtype == torch.float64 else torch.float32
    colors = patches.to(dtype)
    mask = make_patch_mask(size, shape, device=images.device).to(dtype).expand(batch, -1, -1, -1)
    source = F.pad(torch.cat((colors*mask, mask), dim=1), (1, 1, 1, 1))
    angles = p.angles_degrees.to(device=images.device, dtype=dtype)*math.pi/180
    scales = p.scales.to(device=images.device, dtype=dtype)
    factor = p.tile_size / ((size+2)*scales)
    c, s = angles.cos()*factor, angles.sin()*factor
    zero = torch.zeros_like(c)
    # Output-to-input inverse map; positive angles rotate content visually CCW.
    theta = torch.stack((c, -s, zero, s, c, zero), dim=1).reshape(batch, 2, 3)
    grid = F.affine_grid(theta, (batch, 4, p.tile_size, p.tile_size), align_corners=False)
    sampled = F.grid_sample(source, grid, mode="bilinear", padding_mode="zeros", align_corners=False)
    tile_rgb, tile_alpha = sampled[:, :3], sampled[:, 3:4]
    if not bool((tile_alpha.sum((1, 2, 3)) > 0).all()):
        raise ValueError("A transformed mask vanished on the pixel grid; increase minimum scale")
    rgb_canvases, alpha_canvases = [], []
    for i, (top, left) in enumerate(p.positions.tolist()):
        padding = (left, 32-p.tile_size-left, top, 32-p.tile_size-top)
        rgb_canvases.append(F.pad(tile_rgb[i], padding))
        alpha_canvases.append(F.pad(tile_alpha[i], padding))
    rgb = torch.stack(rgb_canvases)
    alpha = torch.stack(alpha_canvases).clamp(0, 1)
    # The premultiplied expression is a convex blend. Clamp only guards roundoff;
    # no patch values or gradients are detached, and sampling is not rethresholded.
    mixed = (rgb+(1-alpha)*images.to(dtype)).clamp(0, 1).to(images.dtype)
    result = torch.where(alpha > 0, mixed, images)
    return EOTResult(result, alpha.to(images.dtype), rgb.to(images.dtype), p)


def eot_overlay(images: Tensor, patch: Tensor, *, shape="square", config=None, seed=None, generator=None) -> EOTResult:
    """Sample and overlay one transform per image. Default seed=None (no reset).

    With rotation/scaling disabled, delegate directly to patch.overlay_patch for
    bitwise equality, including random-placement-only and all-disabled baselines.
    """
    config = _config(config)
    if not config.random_rotation and not config.random_scaling:
        base = overlay_patch(images, patch, shape=shape,
            placement="random" if config.random_placement else "fixed", position=config.position,
            seed=seed, generator=generator)
        return _base_result(base, patch.shape[-1])
    if not isinstance(patch, Tensor) or patch.ndim not in (3, 4):
        raise ValueError("patch must have shape [3,S,S], [1,3,S,S], or [B,3,S,S]")
    if not isinstance(images, Tensor) or images.ndim != 4:
        raise ValueError("images must have shape [B,3,32,32]")
    parameters = sample_eot_parameters(len(images), patch.shape[-1], config=config, seed=seed, generator=generator)
    return render_eot(images, patch, parameters, shape=shape)


def apply_eot(images: Tensor, patch: Tensor, **kwargs) -> Tensor:
    """Tensor-only convenience interface; same options and gradients as eot_overlay."""
    return eot_overlay(images, patch, **kwargs).images


__all__ = ["EOTConfig", "EOTParameters", "EOTResult", "sample_eot_parameters",
           "render_eot", "eot_overlay", "apply_eot"]
