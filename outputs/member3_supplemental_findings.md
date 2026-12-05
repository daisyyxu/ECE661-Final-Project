# Member 3 Supplemental Validation

Read-only verification of the existing Overlay/EOT implementation. No production algorithm/default was changed.

## End-to-end gradient

Status: PASSED. Real-batch classifier forward/backward is run only in full mode.

ResNet18 strict loading, eval/frozen parameters, and one combined Forward/Backward passed; CE=0.10384218.
Parameters/BatchNorm state and patch values stayed unchanged; optimizer steps=0.

| Path | Images | Patch gradient L2 | Finite/nonzero |
| --- | ---: | ---: | --- |
| overlay_square | 32 | 0.0018041936 | yes |
| overlay_circular | 32 | 0.0066818562 | yes |
| eot_square | 32 | 0.16096249 | yes |
| eot_circular | 32 | 0.053094774 | yes |

## 16x16 placement

The current global 30x30 tile is safe but permits only 9 integer tile positions. For 128 sampled transforms,
the realized-angle/scale bound needs tiles 18..30, allowing
9..225 positions (mean 94.1250).
125 samples have a smaller valid tile. 512 corner replays passed without cutting nonzero support;
maximum premultiplied-RGB/alpha replay difference was 3.8146973e-06 (float32 tolerance 2e-5).

These are read-only alternative-bound probes through the existing renderer, NOT a changed production sampler.
A future dynamic policy should be opt-in and versioned: it changes placement distributions/RNG usage and can change rounding.
Exact raster-support translation counts are separate diagnostics, not an implemented clipping/cropping policy.

## Patch area

Primary effective area is sum(alpha), in pixel-equivalents. Also record count(alpha>0), count(alpha>1e-6), and count(alpha>=0.5).
Do not estimate mask area from changed image pixels. The source-area*scale^2 formula is only a continuous proxy.

| Size | Square binary area | Circular binary area | Circular / Square |
| --- | ---: | ---: | ---: |
| 3 | 9 | 5 | 0.555556 |
| 5 | 25 | 13 | 0.520000 |
| 7 | 49 | 29 | 0.591837 |
| 16 | 256 | 172 | 0.671875 |

The 64-configuration measured area table is in member3_patch_area.csv; JSON includes ranges and interpolation-sensitive ratios.
Equal nominal side lengths do not imply equal coverage. Shape ablations should report nominal size AND alpha mass;
area-matched shape experiments, if desired, must be separate opt-in configurations, preserving the current results.

## Experiment consistency

All 8 switch configurations are controllable, and no-geometry modes match the base Overlay bitwise.
For S=16, default fixed baseline center is [23.5, 23.5], but fixed full-EOT center is [16.5, 16.5].
The position keyword denotes different-sized tile origins. For a matched center [15.5,15.5], explicitly choose baseline position (8,8) and full-EOT tile position (1,1).
With the same seed, toggling rotation changed 128 retained scaling samples: switches share a sequential RNG stream.
Toggling placement alone preserves sampled angles/scales; square/circular modes reuse identical geometry at the same seed.
For controlled ablations, replay explicit metadata/common centers. Separate factor-specific RNG streams would be a future behavioral change, not a silent fix.

No clear correctness defect was observed in the tested defaults. Conservative placement, unequal shape area, center semantics, and RNG coupling are experimental-design considerations.

## Evidence and reproduction

Files: member3_supplemental_validation.json/.log, member3_patch_area.csv, member3_placement_ranges.csv.
The original Overlay/EOT reports remain untouched. CPU only; no new CUDA claim is made.

From the project root (each full invocation performs ONE new ResNet18 forward/backward):

```bash
.venv/bin/python test_member3_supplemental.py --batch-size 128 --seed 661 --output-dir outputs/member3_supplemental_retest
```
