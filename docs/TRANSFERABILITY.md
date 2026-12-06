# Untargeted Transferability Evaluation

`transfer.py` evaluates Member 1's existing ResNet18 patches on the adopted
CIFAR-10 VGG16-BN and DenseNet121. It performs inference only and does not
optimize patches, compute training losses, or update classifiers.

## Inputs and reproduction

Start from the `preprocessing` revision recorded in the results JSON. Restore
the existing CIFAR-10 dataset under `data/` and the adopted weights according to
[`PRETRAINED_MODELS.md`](PRETRAINED_MODELS.md). Reuse
`outputs/untargeted/patch_{3,5,7,16}.pt`, `results.json`, and `asr_summary.csv`;
the script never downloads data or weights.

From the project root, with the existing environment:

```bash
.venv/bin/python transfer.py --device cpu --threads 4 --seed 661 --verify-source
```

`--verify-source` additionally reevaluates all 24 ResNet18 conditions to check
baseline reproduction against the published source results. It never retrains.
Omit it to evaluate only the two transfer targets. A second run must use a new
output directory, for example `--out outputs/transferability_retest`, to preserve
the existing evidence. CUDA can be requested explicitly with `--device cuda`;
the JSON and log report the actual device rather than assuming GPU execution.

## Shared evaluation protocol

- All 10,000 test images, original order, batch size 128, final batch of 16 kept.
- Square patches at original side lengths 3, 5, 7, and 16; no rotation or scaling.
- Member 1's `untargeted.predict()` applies the patch before calling the existing
  `dataset.normalize_for_classifier()`. The EOT function is guarded against use.
- Mean `(0.4914, 0.4822, 0.4465)`, std `(0.2471, 0.2435, 0.2616)`.
- Fixed placement is bottom-right `(32-S,32-S)`.
- Random placement uses a fresh CPU generator seeded with 661 for each complete
  evaluation. Each batch samples `torch.randint(33-S, (B,2))`; the stream advances
  across batches. Positions are therefore shared across models and patch types
  at the same size, while each image receives its own sampled position.
- Checkpoints are SHA256-verified, loaded with `strict=True`, frozen, and put in
  `eval()` mode. Model parameters and buffers are fingerprinted before/after.

ASR uses `untargeted.score()`: among images classified correctly by the current
target model on clean inputs, count those classified incorrectly after patching.
Every target uses its own clean-correct denominator. Patched accuracy instead
uses all 10,000 images. CSV accuracy and ASR fields are percentages.

## Baselines and reproducibility

For each size `S`, random noise is generated on CPU with
`torch.rand(100,3,S,S,generator=torch.Generator().manual_seed(661+S))`.
Real-image baselines call Member 1's `real_patches()` on the unaugmented training
dataset: 100 seeded training indices, followed by seeded top-left crop choices.
Both pools assign patch `test_image_index % 100` to each test image.

The results JSON records the tensor hashes of all optimized and baseline
patches, real training indices and crop coordinates, dataset image-array hashes,
source-file hashes, actual environment, and source-reproduction comparisons.
The original Colab run did not publish baseline tensors or their hashes, so
bitwise identity to those original pools cannot be independently certified.
Reevaluation of source metrics provides a separate numerical reproduction check.

## Outputs

All new evidence is written to `outputs/transferability/`:

| File | Content |
| --- | --- |
| `transfer_asr.csv` | 48 target rows: two models × four sizes × two placements × three patch types |
| `transfer_results.json` | Exact counts, source results/rerun, timings, checks, provenance, limitations |
| `transfer_asr_vs_size.png` | Optimized/noise/real comparison for both targets and placements |
| `transfer_comparison.png` | Optimized patch ASR on targets versus published ResNet18 source |
| `test.log` | Actual command, preflight, clean accuracies, each full-test condition, completion |

Before evaluating models, a real-image preflight checks all 24 overlay/baseline
configurations against an independent slice oracle, including pool wraparound,
the short batch, legal positions, and normalization. These preprocessing checks
are separate from classifier accuracy measurements.

## Measured results

The complete evaluation ran on the shared server using **CPU**, four threads,
Python 3.11.17, PyTorch 2.15.0+cpu, and TorchVision 0.29.2+cpu. Total runtime,
including clean evaluation and source reproduction, was 2,104.95 seconds
(35.08 minutes). All 48 target conditions used the full 10,000-image test set.

| Model | Clean correct / 10,000 | Clean accuracy | ASR denominator |
| --- | ---: | ---: | ---: |
| VGG16-BN | 9,400 | 94.00% | 9,400 |
| DenseNet121 | 9,406 | 94.06% | 9,406 |

The following ASRs are percentages; each cell is **Random / Fixed**. Exact
numerators, denominators, and patched accuracies are in the
[`CSV`](../outputs/transferability/transfer_asr.csv) and
[`JSON`](../outputs/transferability/transfer_results.json).

| Target | Size | Optimized patch | Noise | Real-image |
| --- | ---: | ---: | ---: | ---: |
| VGG16-BN | 3 | 11.96 / 0.77 | 3.84 / 0.46 | 2.67 / 0.37 |
| VGG16-BN | 5 | 24.80 / 1.91 | 7.71 / 1.13 | 3.76 / 0.74 |
| VGG16-BN | 7 | 26.76 / 2.51 | 10.34 / 1.88 | 6.43 / 1.49 |
| VGG16-BN | 16 | 75.54 / 56.82 | 45.18 / 25.70 | 40.40 / 19.89 |
| DenseNet121 | 3 | 8.20 / 0.47 | 3.29 / 0.31 | 2.22 / 0.28 |
| DenseNet121 | 5 | 16.06 / 1.19 | 7.13 / 0.87 | 3.63 / 0.66 |
| DenseNet121 | 7 | 19.90 / 2.13 | 10.32 / 1.86 | 6.28 / 1.28 |
| DenseNet121 | 16 | 75.04 / 31.65 | 47.24 / 17.60 | 43.54 / 18.33 |

The ResNet18 reproduction measured 93.07% clean accuracy (9,307 correct).
All 24 source conditions matched the published ASR numerators, denominators,
and patched-correct counts, including both regenerated baseline pools.
The optimized source ASRs, also reproduced here, were:

| Size | Source ResNet18 Random | Source ResNet18 Fixed |
| --- | ---: | ---: |
| 3 | 13.31% | 0.76% |
| 5 | 24.67% | 1.85% |
| 7 | 50.81% | 3.09% |
| 16 | 89.46% | 87.87% |

Every optimized target condition exceeded its corresponding noise and real-image
baseline. At random placement, 16x16 transfers strongly to both targets
(75.54% / 75.04%), while noise already reaches 45.18% / 47.24%. For 7x7,
ASR falls from 50.81% on the source to 26.76% / 19.90% on the targets.
Fixed bottom-right 16x16 patches transfer less strongly: 56.82% on VGG16-BN
and 31.65% on DenseNet121 versus 87.87% on ResNet18. These comparisons use
each model's own clean-correct subset and are descriptive single-seed results.

The 24 real-image protocol checks passed. Model parameters and BatchNorm buffers,
patch/baseline pixels, checkpoint files, and existing project inputs were unchanged.
No training, rotation, or scaling was performed. The
[`baseline comparison figure`](../outputs/transferability/transfer_asr_vs_size.png),
[`source/target comparison figure`](../outputs/transferability/transfer_comparison.png),
and [`raw test log`](../outputs/transferability/test.log) accompany the tables.

## Interpretation limits

One seed and one optimized patch per size are used; no seed variance is measured.
Large patches can induce errors through occlusion, so compare optimized patches
with both baselines. The source patches were trained with EOT on ResNet18; the
transfer evaluation disables rotation/scaling. Small fixed corner patches and
large patches have substantially different spatial effects. Square/circular
equal-area comparisons and targeted attacks are outside this evaluation.
