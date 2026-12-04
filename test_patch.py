"""Mask/overlay unit tests and offline real-CIFAR-10 integration validation.

Run: python test_patch.py --batch-size 128
No classifier, attack loss, patch update, or data download is performed.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import io
import json
from pathlib import Path
import platform
import traceback
import unittest

import torch

from dataset import CIFAR10_CLASSES, CIFAR10_MEAN, CIFAR10_STD, create_dataloaders, normalize_for_classifier
from patch import PATCH_SIZES, MASK_SHAPES, apply_patch, make_patch_mask, overlay_patch, sample_patch_positions

ROOT = Path(__file__).resolve().parent


def reference_mask(size, shape):
    """Independent scalar reference, not the implementation's mask helper."""
    center = (size - 1) / 2
    return torch.tensor([[[shape == "square" or (r-center)**2+(c-center)**2 <= center**2
                           for c in range(size)] for r in range(size)]], dtype=torch.bool)


def pattern(size, *, dtype=torch.float32, device="cpu"):
    r, c = torch.meshgrid(torch.arange(size, device=device), torch.arange(size, device=device), indexing="ij")
    checker = ((r + c) % 2).to(dtype)
    return torch.stack((torch.ones_like(checker), checker, 1-checker))


def verify_overlay(images, patch, result, size, shape):
    assert result.images.shape == images.shape
    assert result.images.dtype == images.dtype and result.images.device == images.device
    assert result.mask.shape == (len(images), 1, 32, 32)
    assert result.mask.dtype == torch.bool and result.mask.device == images.device
    assert result.positions.shape == (len(images), 2) and result.positions.dtype == torch.int64
    assert bool(torch.isfinite(result.images).all())
    assert result.images.min().item() >= 0 and result.images.max().item() <= 1
    expected = images.clone()
    expected_mask = torch.zeros_like(result.mask)
    local = reference_mask(size, shape).to(images.device)
    patches = patch.unsqueeze(0) if patch.ndim == 3 else patch
    for i, (top, left) in enumerate(result.positions.tolist()):
        assert 0 <= top <= 32-size and 0 <= left <= 32-size
        source = patches[0 if len(patches) == 1 else i]
        region = expected[i, :, top:top+size, left:left+size]
        expected[i, :, top:top+size, left:left+size] = torch.where(local, source, region)
        expected_mask[i, :, top:top+size, left:left+size] = local
    assert torch.equal(result.mask, expected_mask)
    assert torch.equal(result.images, expected), "Inside coverage or outside preservation failed"
    outside = ~result.mask.expand_as(images)
    assert torch.equal(result.images[outside], images[outside])


class PatchTests(unittest.TestCase):
    def setUp(self):
        self.images = torch.rand((2, 3, 32, 32), generator=torch.Generator().manual_seed(661))

    def test_masks_all_sizes_and_shapes(self):
        for size in PATCH_SIZES:
            for shape in MASK_SHAPES:
                with self.subTest(size=size, shape=shape):
                    mask = make_patch_mask(size, shape)
                    self.assertTrue(torch.equal(mask, reference_mask(size, shape)))
                    self.assertEqual(mask.dtype, torch.bool)
                    self.assertTrue(torch.equal(mask, mask.flip(-1)))
                    self.assertTrue(torch.equal(mask, mask.flip(-2)))
                    self.assertGreater(int(mask.sum()), 0)
                    if shape == "circular":
                        self.assertLess(int(mask.sum()), size*size)

    def test_all_combinations_exact_overlay(self):
        for size in PATCH_SIZES:
            for shape in MASK_SHAPES:
                for placement in ("fixed", "random"):
                    with self.subTest(size=size, shape=shape, placement=placement):
                        p = pattern(size)
                        out = overlay_patch(self.images, p, shape=shape, placement=placement, seed=661)
                        verify_overlay(self.images, p, out, size, shape)

    def test_four_corners_and_default_position(self):
        for size in PATCH_SIZES:
            for shape in MASK_SHAPES:
                for position in ((0, 0), (0, 32-size), (32-size, 0), (32-size, 32-size)):
                    with self.subTest(size=size, shape=shape, position=position):
                        p = pattern(size)
                        out = overlay_patch(self.images, p, shape=shape, position=position)
                        verify_overlay(self.images, p, out, size, shape)
                        self.assertEqual(out.positions.tolist(), [list(position)] * len(self.images))
                default = sample_patch_positions(2, size)
                self.assertEqual(default.tolist(), [[32-size, 32-size]]*2)

    def test_batch_sizes_shared_and_independent_patches(self):
        for batch in (1, 2, 128):
            images = torch.full((batch, 3, 32, 32), 0.2)
            for patch_batch in (None, 1, batch):
                p = pattern(5)
                if patch_batch is not None:
                    p = p.unsqueeze(0).repeat(patch_batch, 1, 1, 1)
                    if patch_batch > 1:
                        p = p * torch.linspace(0.3, 1, patch_batch).view(-1, 1, 1, 1)
                with self.subTest(batch=batch, patch_batch=patch_batch):
                    out = overlay_patch(images, p, shape="circular", placement="random", seed=661)
                    verify_overlay(images, p, out, 5, "circular")

    def test_dtype_and_noncontiguous_inputs(self):
        for dtype in (torch.float16, torch.bfloat16, torch.float32, torch.float64):
            images = self.images.to(dtype).transpose(2, 3)
            p = pattern(7, dtype=dtype).transpose(1, 2)
            with self.subTest(dtype=dtype):
                out = overlay_patch(images, p, shape="circular")
                verify_overlay(images, p, out, 7, "circular")

    def test_optional_accelerator(self):
        if not torch.cuda.is_available():
            self.skipTest("CUDA unavailable; CPU dtype/device tests still run")
        images = self.images.to("cuda")
        p = pattern(7, device="cuda").requires_grad_(True)
        out = overlay_patch(images, p, shape="circular", placement="random", seed=661)
        verify_overlay(images, p, out, 7, "circular")
        grad, = torch.autograd.grad(out.images.sum(), p)
        self.assertTrue(bool(torch.isfinite(grad).all()) and bool((grad != 0).any()))

    def test_seed_reproducibility_and_rng_isolation(self):
        state = torch.random.get_rng_state().clone()
        a = overlay_patch(self.images, pattern(7), placement="random", seed=661)
        b = overlay_patch(self.images, pattern(7), placement="random", seed=661)
        self.assertTrue(torch.equal(a.positions, b.positions) and torch.equal(a.images, b.images))
        self.assertTrue(torch.equal(state, torch.random.get_rng_state()))
        different = sample_patch_positions(128, 7, placement="random", seed=662)
        same = sample_patch_positions(128, 7, placement="random", seed=661)
        self.assertFalse(torch.equal(same, different))
        expected = torch.randint(26, (128, 2), generator=torch.Generator().manual_seed(661))
        self.assertTrue(torch.equal(same, expected))
        self.assertGreater(len(torch.unique(same, dim=0)), 1)

    def test_generator_stream(self):
        g = torch.Generator().manual_seed(661)
        first = sample_patch_positions(128, 16, placement="random", generator=g)
        second = sample_patch_positions(128, 16, placement="random", generator=g)
        self.assertFalse(torch.equal(first, second))
        g.manual_seed(661)
        self.assertTrue(torch.equal(first, sample_patch_positions(128, 16, placement="random", generator=g)))
        state = g.get_state().clone()
        sample_patch_positions(2, 3, generator=g)
        self.assertTrue(torch.equal(state, g.get_state()))

    def test_analytical_patch_and_image_gradients(self):
        for size in PATCH_SIZES:
            for shape in MASK_SHAPES:
                for shared in (True, False):
                    with self.subTest(size=size, shape=shape, shared=shared):
                        images = self.images.double().requires_grad_(True)
                        p = torch.full((3, size, size) if shared else (2, 3, size, size),
                                       0.4, dtype=torch.float64, requires_grad=True)
                        out = overlay_patch(images, p, shape=shape, placement="random", seed=661)
                        grad_patch, grad_image = torch.autograd.grad(out.images.sum(), (p, images))
                        expected = reference_mask(size, shape).double().expand(3, -1, -1)
                        expected = expected * 2 if shared else expected.unsqueeze(0).expand(2, -1, -1, -1)
                        self.assertTrue(torch.equal(grad_patch, expected))
                        self.assertTrue(torch.equal(grad_image, (~out.mask).expand_as(images).double()))
                        self.assertTrue(bool(torch.isfinite(grad_patch).all()) and bool((grad_patch != 0).any()))

    def test_normalization_gradients(self):
        for shape in MASK_SHAPES:
            p = torch.full((3, 5, 5), 0.4, dtype=torch.float64, requires_grad=True)
            out = apply_patch(self.images.double(), p, shape=shape, placement="random", seed=661)
            grad, = torch.autograd.grad(normalize_for_classifier(out).sum(), p)
            expected = reference_mask(5, shape).double() * 2 / torch.tensor(CIFAR10_STD, dtype=torch.float64).view(3, 1, 1)
            torch.testing.assert_close(grad, expected, rtol=1e-12, atol=1e-12)

    def test_finite_difference_gradcheck(self):
        images = torch.full((1, 3, 32, 32), 0.2, dtype=torch.float64)
        for shape in MASK_SHAPES:
            p = torch.full((3, 3, 3), 0.4, dtype=torch.float64, requires_grad=True)
            self.assertTrue(torch.autograd.gradcheck(
                lambda x: apply_patch(images, x, shape=shape, placement="random", seed=661),
                (p,), eps=1e-6, atol=1e-5, rtol=1e-3))

    def test_no_input_mutation_and_pixel_extremes(self):
        for value in (0.0, 1.0):
            images, p = self.images.clone(), torch.full((3, 16, 16), value)
            original, original_patch = images.clone(), p.clone()
            out = overlay_patch(images, p, shape="circular")
            verify_overlay(images, p, out, 16, "circular")
            self.assertTrue(torch.equal(images, original) and torch.equal(p, original_patch))
            self.assertNotEqual(out.images.data_ptr(), images.data_ptr())
        self.assertTrue(torch.equal(apply_patch(self.images, pattern(5)), overlay_patch(self.images, pattern(5)).images))

    def test_invalid_inputs(self):
        p = pattern(5)
        bad_calls = [
            lambda: apply_patch(self.images[0], p),
            lambda: apply_patch(self.images[:0], p),
            lambda: apply_patch(self.images[:, :1], p),
            lambda: apply_patch(self.images[:, :, :31], p),
            lambda: apply_patch(self.images.long(), p),
            lambda: apply_patch(self.images-1, p),
            lambda: apply_patch(self.images, p.double()),
            lambda: apply_patch(self.images, torch.full_like(p, float("nan"))),
            lambda: apply_patch(self.images, torch.full_like(p, float("inf"))),
            lambda: apply_patch(self.images, p+1),
            lambda: apply_patch(self.images, p[:1]),
            lambda: apply_patch(self.images, p[:, :4]),
            lambda: apply_patch(self.images, p.unsqueeze(0).repeat(3, 1, 1, 1)),
            lambda: apply_patch(self.images, p, shape="triangle"),
            lambda: apply_patch(self.images, p, placement="unknown"),
            lambda: apply_patch(self.images, p, position=(-1, 0)),
            lambda: apply_patch(self.images, p, position=(28, 0)),
            lambda: apply_patch(self.images, p, position=(0.5, 0)),
            lambda: apply_patch(self.images, p, position=(True, 0)),
            lambda: apply_patch(self.images, p, position=(0,)),
            lambda: apply_patch(self.images, p, placement="random", position=(0, 0)),
            lambda: apply_patch(self.images, p, seed=-1),
            lambda: apply_patch(self.images, p, seed=True),
            lambda: apply_patch(self.images, p, seed=2**63),
            lambda: apply_patch(self.images, p, seed=661, generator=torch.Generator()),
            lambda: apply_patch(self.images, p, generator="invalid"),
            lambda: sample_patch_positions(0, 5),
            lambda: sample_patch_positions(True, 5),
            lambda: make_patch_mask(True),
        ]
        for size in (0, 1, 4, 32, 33):
            bad_calls.append(lambda size=size: make_patch_mask(size))
        for i, call in enumerate(bad_calls):
            with self.subTest(case=i), self.assertRaises(ValueError):
                call()


def visualize(images, labels, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    count = min(8, len(images))
    originals = images[:count]
    p = pattern(16, dtype=images.dtype, device=images.device)
    groups = [("Original", originals),
              ("Square S=16", apply_patch(originals, p, shape="square")),
              ("Circular S=16", apply_patch(originals, p, shape="circular"))]
    names = ("original", "square", "circular")
    paths = []
    for name, (title, batch) in zip(names, groups):
        fig, axes = plt.subplots(1, count, figsize=(count*1.6, 2.1), squeeze=False)
        for i, ax in enumerate(axes[0]):
            ax.imshow(batch[i].permute(1, 2, 0).cpu().numpy(), interpolation="nearest")
            ax.set_title(CIFAR10_CLASSES[int(labels[i])], fontsize=9)
            ax.axis("off")
        fig.suptitle(title)
        fig.tight_layout()
        path = output/f"patch_overlay_{name}.png"
        fig.savefig(path, dpi=150)
        plt.close(fig)
        paths.append(path.name)
    fig, axes = plt.subplots(3, count, figsize=(count*1.6, 5.5), squeeze=False)
    for row, (title, batch) in enumerate(groups):
        for i, ax in enumerate(axes[row]):
            ax.imshow(batch[i].permute(1, 2, 0).cpu().numpy(), interpolation="nearest")
            ax.set_title(CIFAR10_CLASSES[int(labels[i])], fontsize=9)
            ax.set_xticks([])
            ax.set_yticks([])
            if i == 0:
                ax.set_ylabel(title, fontsize=9)
    fig.suptitle("CIFAR-10 pixel-space overlays; fixed bottom-right; no optimization")
    fig.tight_layout()
    path = output/"patch_overlay_comparison.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return paths + [path.name]


def integration(data_dir, batch_size, seed, output):
    # Isolate loader shuffling as well as the per-overlay position generator.
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        loaders = create_dataloaders(data_dir=data_dir, batch_size=batch_size,
                                     num_workers=0, download=False, pin_memory=False)
        images, labels = next(iter(loaders.patch_optimization))
    assert len(loaders.patch_optimization.dataset) == 50_000
    assert len(images) == batch_size and images.shape[1:] == (3, 32, 32)
    assert labels.dtype == torch.int64 and bool(((labels >= 0) & (labels < 10)).all())
    before = images.clone()
    cases = []
    for size in PATCH_SIZES:
        for shape in MASK_SHAPES:
            for placement in ("fixed", "random"):
                p = pattern(size).requires_grad_(True)
                out = overlay_patch(images, p, shape=shape, placement=placement, seed=seed)
                verify_overlay(images, p, out, size, shape)
                normalized = normalize_for_classifier(out.images)
                assert normalized.shape == images.shape and bool(torch.isfinite(normalized).all())
                grad, = torch.autograd.grad(normalized.sum(), p)
                expected = reference_mask(size, shape).float() * batch_size / torch.tensor(CIFAR10_STD).view(3, 1, 1)
                torch.testing.assert_close(grad, expected, rtol=1e-5, atol=1e-5)
                assert bool(torch.isfinite(grad).all()) and bool((grad != 0).any())
                cases.append({'size': size, 'shape': shape, 'placement': placement, 'status': 'PASSED',
                              'mask_pixels_per_image': int(reference_mask(size, shape).sum()),
                              'unique_positions': len(torch.unique(out.positions, dim=0)),
                              'positions_first_8': out.positions[:8].tolist(),
                              'pixel_range': [out.images.min().item(), out.images.max().item()],
                              'patch_gradient_finite_nonzero': True})
    assert torch.equal(images, before)
    return {'status': 'PASSED', 'loader': 'patch_optimization', 'download': False,
            'training_split_count': 50_000, 'batch_shape': list(images.shape),
            'dtype': str(images.dtype), 'device': str(images.device),
            'label_range': [int(labels.min()), int(labels.max())],
            'labels_first_8': labels[:8].tolist(), 'batch_sha256': hashlib.sha256(images.numpy().tobytes()).hexdigest(),
            'pixel_range': [float(images.min()), float(images.max())],
            'normalization_mean': list(CIFAR10_MEAN), 'normalization_std': list(CIFAR10_STD),
            'input_unchanged': True, 'combination_count': len(cases), 'cases': cases,
            'visualizations': visualize(images, labels, output)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir', type=Path, default=ROOT/'data')
    parser.add_argument('--output-dir', type=Path, default=ROOT/'outputs')
    parser.add_argument('--batch-size', type=int, default=128)
    parser.add_argument('--seed', type=int, default=661)
    parser.add_argument('--unit-only', action='store_true', help='Do not load CIFAR-10; explicitly report integration as NOT_RUN')
    args = parser.parse_args()
    if not 1 <= args.batch_size <= 50_000:
        parser.error('--batch-size must be between 1 and 50000')
    if not 0 <= args.seed < 2**63:
        parser.error('--seed must be between 0 and 2**63-1')
    args.output_dir.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    log = io.StringIO()
    result = unittest.TextTestRunner(stream=log, verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(PatchTests))
    report = {'timestamp_utc': datetime.now(timezone.utc).isoformat(),
              'status': 'PASSED' if result.wasSuccessful() else 'FAILED',
              'run_type': 'unit_only' if args.unit_only else 'unit_and_real_cifar10_batch',
              'environment': {'python': platform.python_version(), 'torch': torch.__version__,
                              'platform': platform.platform(), 'threads': torch.get_num_threads(),
                              'cuda_available': torch.cuda.is_available()},
              'seed': args.seed, 'source_sha256': {n: hashlib.sha256((ROOT/n).read_bytes()).hexdigest()
                                                 for n in ('patch.py', 'test_patch.py', 'dataset.py')},
              'unit_tests': {'run': result.testsRun, 'failures': len(result.failures),
                             'errors': len(result.errors), 'skipped': len(result.skipped),
                             'skip_reasons': [reason for _, reason in result.skipped]},
              'integration': {'status': 'NOT_RUN'}}
    if result.wasSuccessful() and not args.unit_only:
        try:
            report['integration'] = integration(args.data_dir, args.batch_size, args.seed, args.output_dir)
            log.write(f"\nReal CIFAR-10 integration PASSED: {report['integration']['combination_count']} combinations, batch {args.batch_size}.\n")
        except Exception:
            report['status'] = 'FAILED'
            report['integration'] = {'status': 'FAILED', 'error': traceback.format_exc()}
            log.write(report['integration']['error'])
    log.write(f"\nOverall: {report['status']}; run_type={report['run_type']}\n")
    (args.output_dir/'patch_overlay_validation.json').write_text(json.dumps(report, indent=2)+'\n')
    (args.output_dir/'patch_overlay_validation.log').write_text(log.getvalue())
    print(log.getvalue(), end='')
    raise SystemExit(0 if report['status'] == 'PASSED' else 1)


if __name__ == '__main__':
    main()
