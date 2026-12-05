"""CPU EOT unit tests and offline real-CIFAR-10 batch integration, no training."""

from __future__ import annotations

import argparse
from dataclasses import asdict, replace
from datetime import datetime, timezone
import hashlib
import io
import itertools
import json
import math
from pathlib import Path
import platform
import traceback
import unittest

import torch

from dataset import CIFAR10_CLASSES, create_dataloaders, normalize_for_classifier
from patch import PATCH_SIZES, MASK_SHAPES, overlay_patch
from eot import EOTConfig, EOTParameters, sample_eot_parameters, render_eot, eot_overlay, apply_eot

ROOT = Path(__file__).resolve().parent
SWITCHES = list(itertools.product((False, True), repeat=3))


def config_for(switches, **kwargs):
    return EOTConfig(random_placement=switches[0], random_rotation=switches[1], random_scaling=switches[2], **kwargs)


def pattern(size, *, dtype=torch.float32, device="cpu"):
    row, col = torch.meshgrid(torch.arange(size, device=device), torch.arange(size, device=device), indexing="ij")
    return torch.stack((row.to(dtype)/(size-1), col.to(dtype)/(size-1), (row < col).to(dtype)))


def scalar_mask(size, shape):
    c = (size-1)/2
    return torch.tensor([[[shape == "square" or (y-c)**2+(x-c)**2 <= c*c
                           for x in range(size)] for y in range(size)]], dtype=torch.float64)


def scalar_warp(patch, size, shape, angle, scale, tile):
    """Independent four-neighbor pixel-coordinate reference, no grid functions."""
    mask = scalar_mask(size, shape)
    rgb = torch.zeros((3, tile, tile), dtype=torch.float64)
    alpha = torch.zeros((1, tile, tile), dtype=torch.float64)
    cosine, sine = math.cos(math.radians(angle)), math.sin(math.radians(angle))
    center, out_center = (size-1)/2, (tile-1)/2
    for y in range(tile):
        for x in range(tile):
            dx, dy = x-out_center, y-out_center
            u, v = (cosine*dx-sine*dy)/scale+center, (sine*dx+cosine*dy)/scale+center
            x0, y0 = math.floor(u), math.floor(v)
            for sy in (y0, y0+1):
                for sx in (x0, x0+1):
                    if 0 <= sy < size and 0 <= sx < size:
                        weight = (1-abs(u-sx))*(1-abs(v-sy))*mask[0, sy, sx]
                        rgb[:, y, x] += patch[:, sy, sx]*weight
                        alpha[:, y, x] += weight
    return rgb, alpha


def verify_result(images, result):
    assert result.images.shape == images.shape
    assert result.images.dtype == images.dtype and result.images.device == images.device
    assert result.alpha.shape == (len(images), 1, 32, 32)
    assert result.patch_canvas.shape == images.shape
    assert bool(torch.isfinite(result.images).all()) and bool(torch.isfinite(result.alpha).all())
    assert bool(((result.images >= 0) & (result.images <= 1)).all())
    assert bool(((result.alpha >= 0) & (result.alpha <= 1)).all())
    outside = (result.alpha == 0).expand_as(images)
    assert torch.equal(result.images[outside], images[outside]), 'Background changed where alpha=0'
    p = result.parameters
    assert bool(((p.positions >= 0) & (p.positions+p.tile_size <= 32)).all())
    assert bool((result.alpha.sum((1, 2, 3)) > 0).all())
    for i, (top, left) in enumerate(p.positions.tolist()):
        support = torch.zeros_like(result.alpha[i], dtype=torch.bool)
        support[:, top:top+p.tile_size, left:left+p.tile_size] = True
        assert not bool((result.alpha[i][~support] != 0).any())
        if p.resample:
            tile = result.alpha[i, :, top:top+p.tile_size, left:left+p.tile_size]
            # A transparent guard proves the sampled support was not clipped.
            assert bool((tile[:, (0, -1), :] == 0).all())
            assert bool((tile[:, :, (0, -1)] == 0).all())


class EOTTests(unittest.TestCase):
    def setUp(self):
        self.images = torch.rand((2, 3, 32, 32), generator=torch.Generator().manual_seed(661))*0.6+0.2

    def test_all_disabled_bitwise_base_equivalence(self):
        cfg = config_for((False, False, False))
        for size, shape, batch in itertools.product(PATCH_SIZES, MASK_SHAPES, (1, 2, 128)):
            with self.subTest(size=size, shape=shape, batch=batch):
                images = self.images[:1].expand(batch, -1, -1, -1)
                p = pattern(size)
                base, eot = overlay_patch(images, p, shape=shape), eot_overlay(images, p, shape=shape, config=cfg, seed=661)
                self.assertTrue(torch.equal(base.images, eot.images))
                self.assertTrue(torch.equal(base.mask, eot.alpha.bool()))
                self.assertTrue(torch.equal(base.positions, eot.parameters.positions))

    def test_random_placement_only_bitwise_equivalence(self):
        cfg = config_for((True, False, False))
        for size, shape in itertools.product(PATCH_SIZES, MASK_SHAPES):
            base = overlay_patch(self.images, pattern(size), shape=shape, placement="random", seed=661)
            eot = eot_overlay(self.images, pattern(size), shape=shape, config=cfg, seed=661)
            self.assertTrue(torch.equal(base.images, eot.images))
            self.assertTrue(torch.equal(base.positions, eot.parameters.positions))

    def test_known_rotation_direction(self):
        images = self.images.double()
        for angle, shape in itertools.product((90.0, -90.0, 180.0), MASK_SHAPES):
            cfg = config_for((False, True, False), rotation_degrees=(angle, angle), position=(0, 0))
            patch = pattern(5, dtype=torch.float64)
            result = eot_overlay(images, patch, shape=shape, config=cfg)
            tile = result.parameters.tile_size
            offset = (tile-5)//2
            expected_rgb = torch.zeros((3, tile, tile), dtype=torch.float64)
            expected_alpha = torch.zeros((1, tile, tile), dtype=torch.float64)
            mask = scalar_mask(5, shape)
            expected_rgb[:, offset:offset+5, offset:offset+5] = torch.rot90(patch*mask, int(angle/90), (-2, -1))
            expected_alpha[:, offset:offset+5, offset:offset+5] = torch.rot90(mask, int(angle/90), (-2, -1))
            torch.testing.assert_close(result.patch_canvas[0, :, :tile, :tile], expected_rgb, atol=1e-12, rtol=1e-12)
            torch.testing.assert_close(result.alpha[0, :, :tile, :tile], expected_alpha, atol=1e-12, rtol=1e-12)

    def test_scaling_and_combined_independent_reference(self):
        for angle, scale, shape in itertools.product((0.0, 23.0), (0.7, 1.4), MASK_SHAPES):
            cfg = config_for((False, True, True), rotation_degrees=(angle, angle), scale_range=(scale, scale), position=(0, 0))
            patch = pattern(5, dtype=torch.float64)
            result = eot_overlay(self.images.double(), patch, shape=shape, config=cfg)
            n = result.parameters.tile_size
            rgb, alpha = scalar_warp(patch, 5, shape, angle, scale, n)
            torch.testing.assert_close(result.patch_canvas[0, :, :n, :n], rgb, atol=1e-12, rtol=1e-12)
            torch.testing.assert_close(result.alpha[0, :, :n, :n], alpha, atol=1e-12, rtol=1e-12)

    def test_soft_mask_and_premultiplied_edges(self):
        images = torch.full_like(self.images, 0.4)
        cfg = EOTConfig(rotation_degrees=(23, 23), scale_range=(1.1, 1.1))
        result = eot_overlay(images, torch.ones(3, 7, 7), shape="circular", config=cfg, seed=661)
        verify_result(images, result)
        self.assertTrue(bool(((result.alpha > 0) & (result.alpha < 1)).any()))
        torch.testing.assert_close(result.patch_canvas, result.alpha.expand_as(images), atol=1e-6, rtol=1e-6)
        # Correct edges are alpha*1+(1-alpha)*image, not alpha**2+(1-alpha)*image.
        torch.testing.assert_close(result.images, images+(1-images)*result.alpha, atol=1e-6, rtol=1e-6)

    def test_all_switches_sizes_shapes_and_bounds(self):
        for size, shape, switches in itertools.product(PATCH_SIZES, MASK_SHAPES, SWITCHES):
            with self.subTest(size=size, shape=shape, switches=switches):
                p = pattern(size)
                original, original_patch = self.images.clone(), p.clone()
                out = eot_overlay(self.images, p, shape=shape, config=config_for(switches), seed=661)
                verify_result(self.images, out)
                self.assertTrue(torch.equal(self.images, original) and torch.equal(p, original_patch))

    def test_per_image_sampling_and_disabled_switches(self):
        for switches in SWITCHES:
            p = sample_eot_parameters(128, 7, config=config_for(switches), seed=661)
            if switches[0]:
                self.assertGreater(len(torch.unique(p.positions, dim=0)), 1)
            else:
                self.assertEqual(len(torch.unique(p.positions, dim=0)), 1)
            if switches[1]:
                self.assertEqual(len(torch.unique(p.angles_degrees)), 128)
                self.assertTrue(bool(((p.angles_degrees >= -30) & (p.angles_degrees <= 30)).all()))
            else:
                self.assertTrue(bool((p.angles_degrees == 0).all()))
            if switches[2]:
                self.assertEqual(len(torch.unique(p.scales)), 128)
                self.assertTrue(bool(((p.scales >= 0.8) & (p.scales <= 1.2)).all()))
            else:
                self.assertTrue(bool((p.scales == 1).all()))

    def test_seed_generator_replay_and_rng_isolation(self):
        state = torch.random.get_rng_state().clone()
        a = eot_overlay(self.images, pattern(7), seed=661)
        b = eot_overlay(self.images, pattern(7), seed=661)
        self.assertTrue(torch.equal(a.images, b.images))
        self.assertTrue(torch.equal(state, torch.random.get_rng_state()))
        self.assertTrue(torch.equal(a.images, render_eot(self.images, pattern(7), a.parameters).images))
        g = torch.Generator().manual_seed(661)
        first = eot_overlay(self.images, pattern(7), generator=g)
        second = eot_overlay(self.images, pattern(7), generator=g)
        self.assertFalse(torch.equal(first.images, second.images))
        g.manual_seed(661)
        self.assertTrue(torch.equal(first.images, eot_overlay(self.images, pattern(7), generator=g).images))
        state = g.get_state().clone()
        eot_overlay(self.images, pattern(7), config=config_for((False, False, False)), generator=g)
        self.assertTrue(torch.equal(state, g.get_state()))
        for placement in (False, True):
            identity = eot_overlay(self.images, pattern(7), config=config_for((placement, False, False)), seed=661)
            self.assertTrue(torch.equal(identity.images, render_eot(self.images, pattern(7), identity.parameters).images))

    def test_shared_independent_batches_and_dtypes(self):
        for batch, patch_batch in itertools.product((1, 2, 128), (0, 1, 2)):
            images = self.images[:1].expand(batch, -1, -1, -1)
            patch = pattern(5)
            if patch_batch:
                patch = patch.unsqueeze(0).repeat(1 if patch_batch == 1 else batch, 1, 1, 1)
                patch = patch*torch.linspace(0.3, 1.0, len(patch)).view(-1, 1, 1, 1)
            verify_result(images, eot_overlay(images, patch, shape="circular", seed=661))
        for dtype in (torch.float16, torch.bfloat16, torch.float32, torch.float64):
            images = self.images.to(dtype).transpose(2, 3)
            patch = pattern(7, dtype=dtype).transpose(1, 2)
            verify_result(images, eot_overlay(images, patch, seed=661))

    def test_patch_and_image_gradients(self):
        for size, shape, geometry, shared in itertools.product(PATCH_SIZES, MASK_SHAPES, (False, True), (False, True)):
            images = self.images.double().requires_grad_(True)
            patch = torch.full((3, size, size) if shared else (2, 3, size, size),
                               0.4, dtype=torch.float64, requires_grad=True)
            out = eot_overlay(images, patch, shape=shape, config=config_for((True, geometry, geometry)), seed=661)
            patch_grad, image_grad = torch.autograd.grad(out.images.sum(), (patch, images))
            self.assertTrue(bool(torch.isfinite(patch_grad).all()) and bool((patch_grad != 0).any()))
            torch.testing.assert_close(image_grad, (1-out.alpha).expand_as(images), atol=1e-12, rtol=1e-12)
            if shape == "circular":
                self.assertTrue(bool((patch_grad[..., scalar_mask(size, shape)[0] == 0] == 0).all()))

    def test_finite_difference_gradcheck(self):
        images = torch.full((1, 3, 32, 32), 0.3, dtype=torch.float64)
        for shape in MASK_SHAPES:
            patch = torch.full((3, 3, 3), 0.4, dtype=torch.float64, requires_grad=True)
            self.assertTrue(torch.autograd.gradcheck(
                lambda p: apply_eot(images, p, shape=shape, seed=661), (patch,),
                eps=1e-6, atol=1e-5, rtol=1e-3))

    def test_normalization_and_frozen_classifier(self):
        # A frozen toy classifier is a gradient probe, not a training experiment.
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(661)
            model = torch.nn.Sequential(torch.nn.Conv2d(3, 4, 1), torch.nn.BatchNorm2d(4)).eval().requires_grad_(False)
        snapshot = {n: v.clone() for n, v in model.state_dict().items()}
        patch = torch.full((3, 7, 7), 0.4, requires_grad=True)
        output = apply_eot(self.images, patch, shape="circular", seed=661)
        grad, = torch.autograd.grad(model(normalize_for_classifier(output)).sum(), patch)
        self.assertTrue(bool(torch.isfinite(grad).all()) and bool((grad != 0).any()))
        self.assertTrue(all(not p.requires_grad and p.grad is None for p in model.parameters()))
        self.assertTrue(all(torch.equal(v, snapshot[n]) for n, v in model.state_dict().items()))

    def test_pixel_extremes(self):
        for image_value, patch_value, shape in itertools.product((0.0, 1.0), (0.0, 1.0), MASK_SHAPES):
            images = torch.full_like(self.images, image_value)
            verify_result(images, eot_overlay(images, torch.full((3, 16, 16), patch_value), shape=shape, seed=661))

    def test_explicit_placement_corners(self):
        params = sample_eot_parameters(2, 16, seed=661)
        n = params.tile_size
        for top, left in ((0, 0), (0, 32-n), (32-n, 0), (32-n, 32-n)):
            cfg = EOTConfig(random_placement=False, position=(top, left))
            out = eot_overlay(self.images, pattern(16), config=cfg, seed=661)
            verify_result(self.images, out)
            self.assertEqual(out.parameters.positions.tolist(), [[top, left]]*2)

    def test_config_extrema_and_no_clipping(self):
        for size, shape, angle, scale in itertools.product(PATCH_SIZES, MASK_SHAPES, (-180.0, -45.0, 0.0, 45.0, 180.0), (0.8, 1.2)):
            cfg = EOTConfig(random_placement=False, rotation_degrees=(angle, angle), scale_range=(scale, scale))
            result = eot_overlay(self.images, pattern(size), shape=shape, config=cfg)
            verify_result(self.images, result)

    def test_invalid_configs_inputs_and_replay(self):
        params = sample_eot_parameters(2, 5, seed=661)
        invalid = [lambda: EOTConfig(random_rotation=1), lambda: EOTConfig(rotation_degrees=(30, -30)),
                   lambda: EOTConfig(rotation_degrees=(-181, 0)), lambda: EOTConfig(scale_range=(0, 1)),
                   lambda: EOTConfig(scale_range=(1, float("nan"))), lambda: EOTConfig(position=(0, 0)),
                   lambda: eot_overlay(self.images, pattern(16), config=EOTConfig(scale_range=(2, 3))),
                   lambda: eot_overlay(self.images, pattern(5), config=EOTConfig(random_placement=False, position=(31, 0))),
                   lambda: eot_overlay(self.images-1, pattern(5)), lambda: eot_overlay(self.images, pattern(5).double()),
                   lambda: eot_overlay(self.images, pattern(5), seed=1, generator=torch.Generator()),
                   lambda: eot_overlay(self.images, pattern(5), seed=-1), lambda: eot_overlay(self.images, pattern(5), config="bad"),
                   lambda: render_eot(self.images, pattern(5), replace(params, tile_size=5)),
                   lambda: render_eot(self.images, pattern(5), replace(params, scales=torch.zeros(2))),
                   lambda: render_eot(self.images, pattern(5), replace(params, positions=torch.full((2, 2), -1))),
                   lambda: render_eot(self.images, pattern(5), replace(params, size=7)),
                   lambda: render_eot(self.images, pattern(5), replace(params, angles_degrees=torch.full((2,), float("inf")))),
                   lambda: eot_overlay(self.images, pattern(16), config=EOTConfig(scale_range=(1e308, 1e308))),
                   lambda: eot_overlay(self.images, pattern(16), config=EOTConfig(random_rotation=False, scale_range=(0.0001, 0.0001)))]
        for i, fn in enumerate(invalid):
            with self.subTest(case=i), self.assertRaises(ValueError):
                fn()

    def test_optional_cuda(self):
        if not torch.cuda.is_available():
            self.skipTest("CUDA unavailable; CPU geometry and gradient tests still run")
        images = self.images.to("cuda")
        patch = pattern(7, device="cuda").requires_grad_(True)
        out = eot_overlay(images, patch, shape="circular", seed=661)
        verify_result(images, out)
        grad, = torch.autograd.grad(out.images.sum(), patch)
        self.assertTrue(bool(torch.isfinite(grad).all()) and bool((grad != 0).any()))


def visualize(images, labels, output, seed):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    count = min(8, len(images))
    images, labels = images[:count], labels[:count]
    p = pattern(7)
    square_base = overlay_patch(images, p).images
    circle_base = overlay_patch(images, p, shape="circular").images
    square = eot_overlay(images, p, seed=seed)
    circle = eot_overlay(images, p, shape="circular", seed=seed)
    rows = [("Original", images), ("Square baseline", square_base), ("Square EOT", square.images),
            ("Circular baseline", circle_base), ("Circular EOT", circle.images)]

    def save(name, selected):
        fig, axes = plt.subplots(len(selected), count, figsize=(count*1.75, len(selected)*1.85), squeeze=False)
        for r, (title, batch) in enumerate(selected):
            for i, ax in enumerate(axes[r]):
                ax.imshow(batch[i].permute(1, 2, 0).cpu().numpy(), interpolation="nearest")
                text = CIFAR10_CLASSES[int(labels[i])]
                if title.endswith("EOT"):
                    text += f"\n{square.parameters.angles_degrees[i].item():.1f} deg; {square.parameters.scales[i].item():.2f}x"
                ax.set_title(text, fontsize=8)
                ax.set_xticks([])
                ax.set_yticks([])
                if i == 0:
                    ax.set_ylabel(title, fontsize=9)
        fig.suptitle(f"CIFAR-10; S=7; EOT seed={seed}; no optimization", fontsize=11)
        fig.tight_layout()
        fig.savefig(output/name, dpi=140)
        plt.close(fig)
        return name

    return [save("eot_original.png", [rows[0]]), save("eot_baseline.png", [rows[1], rows[3]]),
            save("eot_square.png", [rows[2]]), save("eot_circular.png", [rows[4]]), save("eot_comparison.png", rows)]


def integration(data_dir, batch_size, seed, output):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        loaders = create_dataloaders(data_dir=data_dir, batch_size=batch_size, num_workers=0, download=False, pin_memory=False)
        images, labels = next(iter(loaders.patch_optimization))
    assert len(loaders.patch_optimization.dataset) == 50_000
    assert images.shape == (batch_size, 3, 32, 32)
    assert labels.dtype == torch.int64 and bool(((labels >= 0) & (labels < 10)).all())
    original = images.clone()
    cases = []
    for size, shape, switches in itertools.product(PATCH_SIZES, MASK_SHAPES, SWITCHES):
        patch = pattern(size).requires_grad_(True)
        cfg = config_for(switches)
        out = eot_overlay(images, patch, shape=shape, config=cfg, seed=seed)
        verify_result(images, out)
        normalized = normalize_for_classifier(out.images)
        assert bool(torch.isfinite(normalized).all())
        grad, = torch.autograd.grad(normalized.sum(), patch)
        assert bool(torch.isfinite(grad).all()) and bool((grad != 0).any())
        if not switches[1] and not switches[2]:
            base = overlay_patch(images, patch, shape=shape, placement="random" if switches[0] else "fixed", seed=seed)
            assert torch.equal(out.images, base.images)
        params = out.parameters
        cases.append({'size': size, 'shape': shape, 'switches': dict(zip(('placement', 'rotation', 'scaling'), switches)),
                      'status': 'PASSED', 'tile_size': params.tile_size,
                      'angle_range_observed': [params.angles_degrees.min().item(), params.angles_degrees.max().item()],
                      'scale_range_observed': [params.scales.min().item(), params.scales.max().item()],
                      'unique_positions': len(torch.unique(params.positions, dim=0)),
                      'pixel_range': [out.images.min().item(), out.images.max().item()],
                      'gradient_abs_max': grad.abs().max().item(), 'gradient_finite_nonzero': True,
                      'positions_first_4': params.positions[:4].tolist()})
    assert torch.equal(images, original)
    return {'status': 'PASSED', 'loader': 'patch_optimization', 'download': False,
            'training_split_count': 50_000, 'batch_shape': list(images.shape),
            'pixel_range': [images.min().item(), images.max().item()],
            'batch_sha256': hashlib.sha256(images.numpy().tobytes()).hexdigest(),
            'labels_first_8': labels[:8].tolist(), 'input_unchanged': True,
            'combination_count': len(cases), 'cases': cases,
            'visualizations': visualize(images, labels, output, seed)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir', type=Path, default=ROOT/'data')
    parser.add_argument('--output-dir', type=Path, default=ROOT/'outputs')
    parser.add_argument('--batch-size', type=int, default=128)
    parser.add_argument('--seed', type=int, default=661)
    parser.add_argument('--unit-only', action='store_true')
    args = parser.parse_args()
    if not 1 <= args.batch_size <= 50_000 or not 0 <= args.seed < 2**63:
        parser.error('Require batch size 1..50000 and seed 0..2**63-1')
    args.output_dir.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    log = io.StringIO()
    result = unittest.TextTestRunner(stream=log, verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(EOTTests))
    report = {'timestamp_utc': datetime.now(timezone.utc).isoformat(),
              'status': 'PASSED' if result.wasSuccessful() else 'FAILED',
              'run_type': 'unit_only' if args.unit_only else 'unit_and_real_cifar10_batch',
              'environment': {'python': platform.python_version(), 'torch': torch.__version__,
                              'platform': platform.platform(), 'threads': torch.get_num_threads(),
                              'cuda_available': torch.cuda.is_available()},
              'seed': args.seed, 'default_config': asdict(EOTConfig()),
              'interpolation': {'mode': 'bilinear', 'padding_mode': 'zeros', 'align_corners': False,
                                'mask_edges': 'soft alpha; premultiplied RGB and alpha warped together'},
              'source_sha256': {n: hashlib.sha256((ROOT/n).read_bytes()).hexdigest()
                               for n in ('eot.py', 'test_eot.py', 'patch.py', 'dataset.py')},
              'unit_tests': {'run': result.testsRun, 'failures': len(result.failures), 'errors': len(result.errors),
                             'skipped': len(result.skipped), 'skip_reasons': [r for _, r in result.skipped]},
              'integration': {'status': 'NOT_RUN'}}
    if result.wasSuccessful() and not args.unit_only:
        try:
            report['integration'] = integration(args.data_dir, args.batch_size, args.seed, args.output_dir)
            log.write(f"\nReal CIFAR-10 EOT integration PASSED: {report['integration']['combination_count']} combinations, batch {args.batch_size}.\n")
        except Exception:
            report['status'] = 'FAILED'
            report['integration'] = {'status': 'FAILED', 'error': traceback.format_exc()}
            log.write(report['integration']['error'])
    log.write(f"\nOverall: {report['status']}; run_type={report['run_type']}\n")
    (args.output_dir/'eot_validation.json').write_text(json.dumps(report, indent=2)+'\n')
    (args.output_dir/'eot_validation.log').write_text(log.getvalue())
    print(log.getvalue(), end='')
    raise SystemExit(0 if report['status'] == 'PASSED' else 1)


if __name__ == '__main__':
    main()
