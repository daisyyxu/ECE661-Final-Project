"""Read-only Member 3 audit: one ResNet18 forward/backward, area and placement.

No optimizer, patch update, model training, data download, or production changes.
--analysis-only skips the classifier entirely and records that limitation.
"""

from __future__ import annotations

import argparse
import csv
from dataclasses import asdict
from datetime import datetime, timezone
import hashlib
import io
import itertools
import json
import math
from pathlib import Path
import platform
import traceback

import torch
import torch.nn.functional as F

from dataset import CIFAR10_MEAN, CIFAR10_STD, create_dataloaders, normalize_for_classifier
from patch import PATCH_SIZES, MASK_SHAPES, make_patch_mask, overlay_patch
from eot import EOTConfig, EOTParameters, sample_eot_parameters, render_eot, eot_overlay

ROOT = Path(__file__).resolve().parent
WEIGHT_RELATIVE = 'compatibility/vendor/PyTorch_CIFAR10/cifar10_models/state_dicts/resnet18.pt'
WEIGHT_SHA256 = '72d30ca70e7d54e24a26628113604c40bc872eb8dc7a44f50ec58c3a1400f1b0'
SOURCE_FILES = ('dataset.py', 'patch.py', 'eot.py', 'test_member3_supplemental.py',
                'compatibility/vendor/PyTorch_CIFAR10/cifar10_models/resnet.py')
SWITCHES = tuple(itertools.product((False, True), repeat=3))


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def stats(values):
    x = torch.as_tensor(values, dtype=torch.float64)
    return {'mean': x.mean().item(), 'std_population': x.std(unbiased=False).item(),
            'min': x.min().item(), 'max': x.max().item()}


def config(switches, **kwargs):
    return EOTConfig(random_placement=switches[0], random_rotation=switches[1], random_scaling=switches[2], **kwargs)


def center(parameters):
    return parameters.positions.to(torch.float64)+(parameters.tile_size-1)/2


def area_analysis(images, seed):
    rows, details, parameter_cache = [], [], {}
    with torch.no_grad():
        for size, shape, switches in itertools.product(PATCH_SIZES, MASK_SHAPES, SWITCHES):
            source_area = make_patch_mask(size, shape).sum().item()
            patch = torch.full((3, size, size), 0.5, dtype=images.dtype)
            result = eot_overlay(images, patch, shape=shape, config=config(switches), seed=seed)
            alpha, p = result.alpha, result.parameters
            assert bool(torch.isfinite(alpha).all()) and bool(((alpha >= 0) & (alpha <= 1)).all())
            parameter_cache[(size, shape, switches)] = p
            mass = alpha.sum((1, 2, 3), dtype=torch.float64)
            metrics = {'alpha_mass': mass, 'support_gt0': (alpha > 0).sum((1, 2, 3)),
                       'support_gt1e-6': (alpha > 1e-6).sum((1, 2, 3)),
                       'coverage_ge_half': (alpha >= 0.5).sum((1, 2, 3)),
                       'mass_div_source_area_scale_squared': mass/(source_area*p.scales.square())}
            baseline_exact = None
            if not switches[1] and not switches[2]:
                base = overlay_patch(images, patch, shape=shape, placement='random' if switches[0] else 'fixed', seed=seed)
                baseline_exact = torch.equal(result.images, base.images)
                assert baseline_exact and bool((mass == source_area).all())
            summaries = {name: stats(value) for name, value in metrics.items()}
            row = {'size': size, 'shape': shape, 'random_placement': switches[0],
                   'random_rotation': switches[1], 'random_scaling': switches[2],
                   'source_binary_area': source_area, 'tile_size': p.tile_size,
                   'baseline_exact': baseline_exact}
            for name, summary in summaries.items():
                row.update({name+'_'+key: value for key, value in summary.items()})
            row['alpha_mass_mean_percent_image'] = summaries['alpha_mass']['mean']/1024*100
            row['continuous_scale_squared_proxy_mean'] = (source_area*p.scales.square()).mean().item()
            rows.append(row)
            details.append({'size': size, 'shape': shape, 'config': asdict(config(switches)),
                            'metrics': summaries, 'first_4_alpha_mass': mass[:4].tolist(),
                            'baseline_exact': baseline_exact})
    return {'status': 'PASSED', 'configuration_count': len(details), 'images_per_configuration': len(images),
            'definitions': {'alpha_mass': 'sum(alpha): primary pixel-equivalent weighted coverage; percent is /1024*100',
                            'support_gt0': 'count(alpha>0): exact numeric support, including tiny interpolation values',
                            'support_gt1e-6': 'count(alpha>1e-6): thresholded diagnostic support, not primary area',
                            'coverage_ge_half': 'count(alpha>=0.5): half-coverage diagnostic; threshold is a convention',
                            'scale_squared_proxy': 'source discrete area * sampled_scale**2; continuous proxy, not a raster equality'},
            'nominal_areas': {str(size): {shape: int(make_patch_mask(size, shape).sum()) for shape in MASK_SHAPES}
                              for size in PATCH_SIZES}, 'cases': details}, rows, parameter_cache


def actual_sample_tile(angle, scale, size=16):
    """Analysis-only bound with the SAME halo/guard/parity as the current code.

    Uses the realized angle/scale, not the configuration maxima. This is NOT
    installed into EOT sampling and does NOT alter any production default.
    """
    extent = (size+1)*scale*(abs(math.cos(math.radians(angle)))+abs(math.sin(math.radians(angle))))
    tile = math.ceil(extent-1e-10)+2
    return tile+(tile-size) % 2


def placement_analysis(images, seed):
    rows, summaries = [], {}
    max_diff = 0.0
    with torch.no_grad():
        patch = torch.full((3, 16, 16), 0.5, dtype=images.dtype)
        for shape in MASK_SHAPES:
            original = eot_overlay(images, patch, shape=shape, seed=seed)
            p, shape_rows = original.parameters, []
            assert p.tile_size == 30
            for i in range(len(images)):
                angle, scale = p.angles_degrees[i].item(), p.scales[i].item()
                tile = actual_sample_tile(angle, scale)
                assert 16 <= tile <= 30 and (30-tile) % 2 == 0
                margin = (30-tile)//2
                top, left = p.positions[i].tolist()
                old_alpha = original.alpha[i, :, top:top+30, left:left+30]
                old_rgb = original.patch_canvas[i, :, top:top+30, left:left+30]
                # Inspect the excluded margin; it must be exactly transparent.
                retained = torch.zeros_like(old_alpha, dtype=torch.bool)
                retained[:, margin:margin+tile, margin:margin+tile] = True
                assert not bool((old_alpha[~retained] != 0).any()), 'Candidate would cut nonzero patch support'
                inner_alpha = old_alpha[:, margin:margin+tile, margin:margin+tile]
                inner_rgb = old_rgb[:, margin:margin+tile, margin:margin+tile]
                local_max = 0.0
                for probe_position in ((0, 0), (32-tile, 32-tile)):
                    replay = EOTParameters(16, p.angles_degrees[i:i+1], p.scales[i:i+1],
                                           torch.tensor([probe_position], dtype=torch.int64), tile, True)
                    smaller = render_eot(images[i:i+1], patch, replay, shape=shape)
                    y, x = probe_position
                    a = smaller.alpha[0, :, y:y+tile, x:x+tile]
                    rgb = smaller.patch_canvas[0, :, y:y+tile, x:x+tile]
                    local_max = max(local_max, (a-inner_alpha).abs().max().item(), (rgb-inner_rgb).abs().max().item())
                assert local_max <= 2e-5, 'Candidate replay exceeds float32 tolerance'
                support_y, support_x = torch.where(old_alpha[0] > 0)
                height, width = int(support_y.max()-support_y.min()+1), int(support_x.max()-support_x.min()+1)
                row = {'shape': shape, 'sample': i, 'angle_degrees': angle, 'scale': scale,
                       'current_tile': 30, 'current_max_top_left': 2, 'current_legal_positions': 9,
                       'realized_bound_tile': tile, 'candidate_max_top_left': 32-tile,
                       'candidate_legal_positions': (33-tile)**2,
                       'raster_support_height': height, 'raster_support_width': width,
                       'raster_support_integer_translations': (33-height)*(33-width),
                       'excluded_margin_alpha_nonzero': False, 'probe_max_abs_difference': local_max}
                shape_rows.append(row)
                rows.append(row)
                max_diff = max(max_diff, local_max)
            summaries[shape] = {'samples': len(shape_rows), 'current_tile': 30, 'current_positions_per_image': 9,
                'candidate_tile': stats([r['realized_bound_tile'] for r in shape_rows]),
                'candidate_positions': stats([r['candidate_legal_positions'] for r in shape_rows]),
                'samples_with_smaller_tile': sum(r['realized_bound_tile'] < 30 for r in shape_rows),
                'raster_support_integer_translations': stats([r['raster_support_integer_translations'] for r in shape_rows])}
    return {'status': 'PASSED', 'production_policy_changed': False, 'summaries': summaries,
            'probe_max_abs_difference': max_diff, 'corner_replay_probes': len(rows)*2,
            'nonzero_patch_pixels_clipped': False,
            'interpretation': 'Global tile is safe but conservative. Per-realization bounds can expand placement. '
                'Replays are read-only probes via existing API, not an activated sampler change. '
                'Rerendering may change floating-point rounding; thresholds and RNG/distribution policy must be versioned.'}, rows


def consistency_analysis(parameters, images, seed):
    fixed_rows, modes = [], []
    for size in PATCH_SIZES:
        base = parameters[(size, 'square', (False, False, False))]
        transformed = parameters[(size, 'square', (False, True, True))]
        common_center = 16.0 if size % 2 else 15.5
        base_origin = int(common_center-(size-1)/2)
        geometry_origin = int(common_center-(transformed.tile_size-1)/2)
        assert 0 <= base_origin <= 32-size and 0 <= geometry_origin <= 32-transformed.tile_size
        fixed_rows.append({'size': size, 'baseline_tile': size, 'eot_tile': transformed.tile_size,
            'default_baseline_center_yx': center(base)[0].tolist(),
            'default_eot_center_yx': center(transformed)[0].tolist(),
            'matched_center_yx_example': [common_center]*2,
            'matched_baseline_position': [base_origin]*2, 'matched_eot_tile_position': [geometry_origin]*2})
    for switches in SWITCHES:
        p = parameters[(16, 'square', switches)]
        assert switches[1] or bool((p.angles_degrees == 0).all())
        assert switches[2] or bool((p.scales == 1).all())
        assert switches[0] or len(torch.unique(p.positions, dim=0)) == 1
        modes.append({'placement': switches[0], 'rotation': switches[1], 'scaling': switches[2],
                      'tile_size': p.tile_size, 'unique_positions': len(torch.unique(p.positions, dim=0)),
                      'position_min': p.positions.min(0).values.tolist(), 'position_max': p.positions.max(0).values.tolist()})
    full = parameters[(16, 'square', (True, True, True))]
    fixed = parameters[(16, 'square', (False, True, True))]
    no_rotation = parameters[(16, 'square', (True, False, True))]
    no_scaling = parameters[(16, 'square', (True, True, False))]
    circle = parameters[(16, 'circular', (True, True, True))]
    assert torch.equal(full.angles_degrees, fixed.angles_degrees) and torch.equal(full.scales, fixed.scales)
    assert torch.equal(full.angles_degrees, circle.angles_degrees) and torch.equal(full.scales, circle.scales)
    assert torch.equal(full.positions, circle.positions)
    # A matched-center identity replay is representable with the current API.
    identity_positions = full.positions+(full.tile_size-16)//2
    identity = EOTParameters(16, torch.zeros(len(images), dtype=torch.float64), torch.ones(len(images), dtype=torch.float64),
                             identity_positions, 16, False)
    with torch.no_grad():
        render_eot(images, torch.full((3, 16, 16), 0.5), identity)
    assert torch.equal(center(full), center(identity))
    return {'status': 'PASSED', 'mode_count': len(modes), 'modes': modes,
            'baseline_and_placement_only_bitwise_equivalence_checked_in_area_matrix': True,
            'placement_toggle_preserves_sampled_angles_scales': True,
            'shape_toggle_preserves_sampled_geometry': True,
            'rotation_toggle_same_seed_scale_mismatch_count': int((full.scales != no_rotation.scales).sum()),
            'scaling_toggle_same_seed_angle_mismatch_count': int((full.angles_degrees != no_scaling.angles_degrees).sum()),
            'fixed_center_comparison': fixed_rows, 'matched_random_identity_center_replay_verified': True,
            'notes': ['Switches are independent API controls, not independent RNG streams.',
                      'Equal seed does not guarantee matching retained transforms after a switch changes draw count.',
                      'Fixed position denotes a safe tile origin with geometry, but the SxS patch origin without geometry.',
                      'The matched-center demonstration is validation-only, not a changed default experiment.']}


def state_sha(model):
    digest = hashlib.sha256()
    for name, value in model.state_dict().items():
        digest.update(name.encode())
        digest.update(value.cpu().numpy().tobytes())
    return digest.hexdigest()


def end_to_end_once(images, labels, weights, seed, progress):
    from compatibility.vendor.PyTorch_CIFAR10.cifar10_models.resnet import resnet18
    assert torch.is_grad_enabled()
    checkpoint_hash = sha256(weights)
    assert checkpoint_hash == WEIGHT_SHA256, 'Checkpoint is not the previously verified ResNet18'
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        model = resnet18(pretrained=False)
    state = torch.load(weights, map_location='cpu', weights_only=True)
    mismatch = model.load_state_dict(state, strict=True)
    assert not mismatch.missing_keys and not mismatch.unexpected_keys
    model.eval().requires_grad_(False)
    before_state = state_sha(model)
    group = len(images)//4
    patches = torch.full((4, 3, 7, 7), 0.5, dtype=images.dtype, requires_grad=True)
    initial_patches = patches.clone()
    names = ('overlay_square', 'overlay_circular', 'eot_square', 'eot_circular')
    batch_parts = []
    for i, name in enumerate(names):
        pixels = images[i*group:(i+1)*group]
        shape = 'circular' if name.endswith('circular') else 'square'
        if name.startswith('overlay'):
            output = overlay_patch(pixels, patches[i], shape=shape).images
        else:
            output = eot_overlay(pixels, patches[i], shape=shape, seed=seed).images
        batch_parts.append(output)
    counters = {'model_forward': 0, 'patch_backward_hook': 0}
    progress['counters'] = counters

    def forward_hook(module, inputs, output):
        counters['model_forward'] += 1

    def backward_hook(gradient):
        counters['patch_backward_hook'] += 1
        return gradient

    handle = model.register_forward_hook(forward_hook)
    gradient_handle = patches.register_hook(backward_hook)
    logits = model(normalize_for_classifier(torch.cat(batch_parts)))  # ONE model forward
    assert logits.shape == (len(images), 10) and bool(torch.isfinite(logits).all())
    losses = F.cross_entropy(logits, labels, reduction='none')
    loss = losses.mean()
    assert bool(torch.isfinite(loss))
    loss.backward()  # ONE backward; no optimizer or update
    handle.remove()
    gradient_handle.remove()
    assert counters == {'model_forward': 1, 'patch_backward_hook': 1}
    assert patches.grad is not None and bool(torch.isfinite(patches.grad).all())
    case_results = []
    for i, name in enumerate(names):
        gradient = patches.grad[i]
        assert bool((gradient != 0).any()), name+' has zero patch gradient'
        case_results.append({'mode': name, 'images': group,
            'gradient_finite': True, 'gradient_nonzero': True, 'gradient_abs_max': gradient.abs().max().item(),
            'gradient_l1': gradient.abs().sum().item(), 'gradient_l2': gradient.norm().item(),
            'nonzero_elements': int((gradient != 0).sum()), 'mean_cross_entropy': losses[i*group:(i+1)*group].mean().item()})
    assert all(not p.requires_grad and p.grad is None for p in model.parameters())
    assert state_sha(model) == before_state and sha256(weights) == checkpoint_hash
    assert torch.equal(patches, initial_patches)
    return {'status': 'PASSED', 'model': 'CIFAR-10 pretrained ResNet18', 'strict_loading': True,
            'checkpoint_sha256': checkpoint_hash, 'model_eval': True, 'model_parameters_frozen': True,
            'model_parameter_gradients_none': True, 'model_state_including_batchnorm_unchanged': True,
            'input_shape': list(images.shape), 'output_shape': list(logits.shape), 'patch_size': 7,
            'loss': 'CrossEntropy with real CIFAR-10 labels; one mean over concatenated groups',
            'cross_entropy': loss.item(), 'counters': counters, 'optimizer_steps': 0, 'patch_values_unchanged': True,
            'cases': case_results,
            'interpretation': 'Four disjoint image groups share one forward/backward. Group losses/gradient magnitudes are not controlled performance comparisons.'}


def findings_markdown(report):
    lines = ['# Member 3 Supplemental Validation', '',
        'Read-only verification of the existing Overlay/EOT implementation. No production algorithm/default was changed.', '',
        '## End-to-end gradient', '']
    end = report.get('end_to_end', {})
    lines.append(f"Status: {end.get('status', 'NOT_RUN')}. Real-batch classifier forward/backward is run only in full mode.")
    if end.get('status') == 'PASSED':
        lines += ['', f"ResNet18 strict loading, eval/frozen parameters, and one combined Forward/Backward passed; CE={end['cross_entropy']:.8f}.",
                  'Parameters/BatchNorm state and patch values stayed unchanged; optimizer steps=0.', '',
                  '| Path | Images | Patch gradient L2 | Finite/nonzero |', '| --- | ---: | ---: | --- |']
        lines += [f"| {r['mode']} | {r['images']} | {r['gradient_l2']:.8g} | yes |" for r in end['cases']]
    if 'placement' in report:
        p = report['placement']
        s = p['summaries']['square']
        lines += ['', '## 16x16 placement', '',
                  f"The current global 30x30 tile is safe but permits only 9 integer tile positions. For {s['samples']} sampled transforms,",
                  f"the realized-angle/scale bound needs tiles {s['candidate_tile']['min']:.0f}..{s['candidate_tile']['max']:.0f}, allowing",
                  f"{s['candidate_positions']['min']:.0f}..{s['candidate_positions']['max']:.0f} positions (mean {s['candidate_positions']['mean']:.4f}).",
                  f"{s['samples_with_smaller_tile']} samples have a smaller valid tile. {p['corner_replay_probes']} corner replays passed without cutting nonzero support;",
                  f"maximum premultiplied-RGB/alpha replay difference was {p['probe_max_abs_difference']:.8g} (float32 tolerance 2e-5).", '',
                  'These are read-only alternative-bound probes through the existing renderer, NOT a changed production sampler.',
                  'A future dynamic policy should be opt-in and versioned: it changes placement distributions/RNG usage and can change rounding.',
                  'Exact raster-support translation counts are separate diagnostics, not an implemented clipping/cropping policy.']
    if 'area' in report:
        lines += ['', '## Patch area', '',
                  'Primary effective area is sum(alpha), in pixel-equivalents. Also record count(alpha>0), count(alpha>1e-6), and count(alpha>=0.5).',
                  'Do not estimate mask area from changed image pixels. The source-area*scale^2 formula is only a continuous proxy.', '',
                  '| Size | Square binary area | Circular binary area | Circular / Square |', '| --- | ---: | ---: | ---: |']
        for size, areas in report['area']['nominal_areas'].items():
            lines.append(f"| {size} | {areas['square']} | {areas['circular']} | {areas['circular']/areas['square']:.6f} |")
        lines += ['', 'The 64-configuration measured area table is in member3_patch_area.csv; JSON includes ranges and interpolation-sensitive ratios.',
                  'Equal nominal side lengths do not imply equal coverage. Shape ablations should report nominal size AND alpha mass;',
                  'area-matched shape experiments, if desired, must be separate opt-in configurations, preserving the current results.']
    if 'consistency' in report:
        c = report['consistency']
        row = next(r for r in c['fixed_center_comparison'] if r['size'] == 16)
        lines += ['', '## Experiment consistency', '',
                  'All 8 switch configurations are controllable, and no-geometry modes match the base Overlay bitwise.',
                  f"For S=16, default fixed baseline center is {row['default_baseline_center_yx']}, but fixed full-EOT center is {row['default_eot_center_yx']}.",
                  'The position keyword denotes different-sized tile origins. For a matched center [15.5,15.5], explicitly choose baseline position (8,8) and full-EOT tile position (1,1).',
                  f"With the same seed, toggling rotation changed {c['rotation_toggle_same_seed_scale_mismatch_count']} retained scaling samples: switches share a sequential RNG stream.",
                  'Toggling placement alone preserves sampled angles/scales; square/circular modes reuse identical geometry at the same seed.',
                  'For controlled ablations, replay explicit metadata/common centers. Separate factor-specific RNG streams would be a future behavioral change, not a silent fix.', '',
                  'No clear correctness defect was observed in the tested defaults. Conservative placement, unequal shape area, center semantics, and RNG coupling are experimental-design considerations.']
    lines += ['', '## Evidence and reproduction', '',
              'Files: member3_supplemental_validation.json/.log, member3_patch_area.csv, member3_placement_ranges.csv.',
              'The original Overlay/EOT reports remain untouched. CPU only; no new CUDA claim is made.', '',
              'From the project root (each full invocation performs ONE new ResNet18 forward/backward):', '', '```bash',
              '.venv/bin/python test_member3_supplemental.py --batch-size 128 --seed 661 --output-dir outputs/member3_supplemental_retest',
              '```', '']
    return '\n'.join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir', type=Path, default=ROOT/'data')
    parser.add_argument('--weights', type=Path, default=ROOT/WEIGHT_RELATIVE)
    parser.add_argument('--output-dir', type=Path, default=ROOT/'outputs')
    parser.add_argument('--batch-size', type=int, default=128)
    parser.add_argument('--seed', type=int, default=661)
    parser.add_argument('--analysis-only', action='store_true', help='Skip classifier/CE/backward entirely; report NOT_RUN')
    args = parser.parse_args()
    if not 4 <= args.batch_size <= 50_000 or args.batch_size % 4 or not 0 <= args.seed < 2**63:
        parser.error('Require batch size divisible by 4 in [4,50000] and seed in [0,2**63-1]')
    outputs = ('member3_supplemental_validation.json', 'member3_supplemental_validation.log',
               'member3_patch_area.csv', 'member3_placement_ranges.csv', 'member3_supplemental_findings.md')
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if any((args.output_dir/name).exists() for name in outputs):
        parser.error('Existing supplemental evidence would be overwritten; use a new --output-dir')
    torch.set_num_threads(4)
    before = {n: sha256(ROOT/n) for n in SOURCE_FILES}
    report = {'timestamp_utc': datetime.now(timezone.utc).isoformat(), 'status': 'RUNNING',
              'run_type': 'analysis_only' if args.analysis_only else 'supplemental_with_one_classifier_forward_backward',
              'environment': {'python': platform.python_version(), 'torch': torch.__version__, 'platform': platform.platform(),
                              'device': 'cpu', 'threads': torch.get_num_threads()},
              'seed': args.seed, 'default_eot_config': asdict(EOTConfig()),
              'normalization': {'mean': CIFAR10_MEAN, 'std': CIFAR10_STD}, 'source_sha256': before,
              'end_to_end': {'status': 'NOT_RUN'}}
    log = io.StringIO()
    try:
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(args.seed)
            loader = create_dataloaders(data_dir=args.data_dir, batch_size=args.batch_size,
                                        num_workers=0, download=False, pin_memory=False).patch_optimization
            images, labels = next(iter(loader))
        assert images.shape == (args.batch_size, 3, 32, 32) and len(loader.dataset) == 50_000
        assert labels.dtype == torch.int64 and bool(((labels >= 0) & (labels <= 9)).all())
        report['data'] = {'loader': 'patch_optimization', 'download': False, 'batch_shape': list(images.shape),
                          'batch_sha256': hashlib.sha256(images.numpy().tobytes()).hexdigest(), 'labels_first_8': labels[:8].tolist()}
        report['area'], area_rows, cache = area_analysis(images, args.seed)
        log.write('Patch area: 64 configurations measured; baseline/placement-only equality PASSED.\n')
        report['placement'], placement_rows = placement_analysis(images, args.seed)
        log.write(f"Placement: {report['placement']['corner_replay_probes']} read-only dynamic-bound corner probes PASSED; defaults unchanged.\n")
        report['consistency'] = consistency_analysis(cache, images, args.seed)
        log.write('Consistency: all 8 controls checked; fixed-center semantics and shared RNG effects recorded.\n')
        if not args.analysis_only:
            progress = {'status': 'STARTED'}
            report['end_to_end'] = progress
            report['end_to_end'] = end_to_end_once(images, labels, args.weights, args.seed, progress)
            log.write('End-to-end: strict pretrained ResNet18 + real labels + CE; exactly ONE forward and ONE backward PASSED.\n')
            for row in report['end_to_end']['cases']:
                log.write(f"{row['mode']}: finite/nonzero gradient; L2={row['gradient_l2']:.10g}; abs_max={row['gradient_abs_max']:.10g}\n")
        assert before == {n: sha256(ROOT/n) for n in SOURCE_FILES}
        report['existing_sources_unchanged'] = True
        report['status'] = 'ANALYSIS_ONLY' if args.analysis_only else 'PASSED_WITH_METHODOLOGY_NOTES'
        for filename, rows in (('member3_patch_area.csv', area_rows), ('member3_placement_ranges.csv', placement_rows)):
            with (args.output_dir/filename).open('w', newline='') as stream:
                writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
    except Exception:
        report['status'] = 'FAILED'
        if report['end_to_end'].get('status') == 'STARTED':
            report['end_to_end']['status'] = 'FAILED'
        report['error'] = traceback.format_exc()
        log.write(report['error'])
    log.write('Overall: '+report['status']+'; no production algorithms/defaults modified.\n')
    (args.output_dir/outputs[0]).write_text(json.dumps(report, indent=2)+'\n')
    (args.output_dir/outputs[1]).write_text(log.getvalue())
    (args.output_dir/outputs[4]).write_text(findings_markdown(report))
    print(log.getvalue(), end='')
    raise SystemExit(1 if report['status'] == 'FAILED' else 0)


if __name__ == '__main__':
    main()
