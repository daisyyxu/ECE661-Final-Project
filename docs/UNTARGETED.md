# Member 1: Untargeted Patch Attacks on ResNet18

`untargeted.py` optimizes adversarial patches against the CIFAR-10 ResNet18,
compares them with random-noise and real-image baselines, and reports untargeted
attack success rate (ASR). It reuses `dataset.py`, `patch.py`, and `eot.py`
without modifying them.

Research question: how does patch size affect misclassification, and do
optimized patches do more than simple occlusion?

## Files

| File | Content |
| --- | --- |
| `untargeted.py` | Training, baselines, evaluation, plotting |
| `member1_untargeted_colab.ipynb` | Colab GPU notebook (contains a copy of the script) |
| `outputs/untargeted/patch_{3,5,7,16}.pt` | Optimized patches |
| `outputs/untargeted/results.json` | Metrics and run settings |
| `outputs/untargeted/asr_vs_size.png` | ASR versus patch size |
| `outputs/untargeted/patches.png` | Patch visualization |

## Settings

| Setting | Value |
| --- | --- |
| Model | Pretrained CIFAR-10 ResNet18, eval mode, frozen, SHA256 verified before loading |
| Patch | Square 3 / 5 / 7 / 16, pixel range [0,1], random initialization |
| Loss | Maximize true-label cross-entropy |
| Optimizer | Adam, lr 0.05, batch 128, 3000 steps per size, clamp to [0,1] after each step |
| Training transforms | EOT: random placement, rotation ±30°, scale 0.8–1.2 |
| Training data | CIFAR-10 training set |
| Evaluation data | CIFAR-10 test set, 10,000 images |
| Evaluation transforms | Nominal size, no rotation; random (per image) and fixed (bottom-right) |
| Seed | 661 |
| Baselines | Random noise and random training-image crops, 100 patches each, assigned by image index |
| ASR | Share of originally correct test images misclassified after patching |

## Reproduction

Run from the project root after restoring weights as described in
[`PRETRAINED_MODELS.md`](PRETRAINED_MODELS.md):

```bash
python untargeted.py --steps 3000 --out outputs/untargeted_retest
python untargeted.py --steps 50 --sizes 7 --out outputs/untargeted_quick   # quick check
```

## Using the Patches

```python
import torch
from patch import apply_patch
from dataset import normalize_for_classifier

patch = torch.load("outputs/untargeted/patch_7.pt", map_location="cpu", weights_only=True)  # [3,7,7]
generator = torch.Generator().manual_seed(661)  # one generator for the whole test set, in order
patched = apply_patch(images, patch, placement="random", generator=generator)  # images: [B,3,32,32] in [0,1]
logits = model(normalize_for_classifier(patched))  # patch first, then normalize
```

To reproduce the same test positions, use batch size 128, do not shuffle the
test set, and create a new seed-661 generator for each patch evaluation.

## Results

Clean accuracy is 93.07% (9307 originally correct images). Patched accuracy for
optimized patches at random placement is 82.17% (3×3), 71.86% (5×5),
46.98% (7×7), and 10.38% (16×16).

| Size | Placement | Optimized ASR | Noise ASR | Real-image ASR |
| --- | --- | --- | --- | --- |
| 3 | random | 13.31% | 4.38% | 3.00% |
| 3 | fixed | 0.76% | 0.43% | 0.45% |
| 5 | random | 24.67% | 9.04% | 4.54% |
| 5 | fixed | 1.85% | 1.09% | 0.82% |
| 7 | random | 50.81% | 12.82% | 7.68% |
| 7 | fixed | 3.09% | 1.70% | 1.51% |
| 16 | random | 89.46% | 48.47% | 44.11% |
| 16 | fixed | 87.87% | 26.53% | 20.63% |

## Analysis

- **Larger patches cause more errors** at random placement: 13.3% → 24.7% → 50.8% → 89.5%.
- **Optimization beats occlusion**: every optimized patch exceeds both baselines.
  At random placement the margin over noise is 8.9, 15.6, 38.0, and 41.0 points.
- **Occlusion matters at 16×16**: noise reaches 48.5% and real-image crops 44.1%.
- **Fixed bottom-right placement**: 3×3, 5×5, and 7×7 reach only 0.8–3.1%, while
  16×16 reaches 87.9%. A possible reason is that small corner patches rarely
  cover or disturb the object; this has not been verified.
- **Training curves**: single-batch cross-entropy fluctuates considerably. 16×16
  plateaus after about 100 steps; late 7×7 values range from about 2.3 to 3.0.
- **Visual patterns** (`outputs/untargeted/patches.png`): colors are highly
  saturated. The share of channel values within 0.02 of 0 or 1 is 100% (3×3),
  97% (5×5), 84% (7×7), and 59% (16×16). The 3×3 and 5×5 patches form solid
  color blocks such as blue, magenta, and red; 16×16 has fine texture with many
  green and yellow edge pixels. No recognizable object shape was observed.

## Limitations

- With default EOT, the 16×16 tile is 30×30 and allows only 9 training positions.
- "Fixed" means bottom-right only, not fixed placement in general.
- Each configuration uses a single seed; no variance is reported.
- Judge large patches by their margin over the baselines.
- Final results were produced on a Colab GPU; no course TPU capacity was
  available that evening.
- `.gitignore` excludes `*.pt`; use `git add -f` to commit patches.

## Coordination

- Targeted attacks (Member 2) should use the same test set, placement, and seed.
- Transferability to VGG16-BN and DenseNet121 and the placement/shape ablations
  belong to Member 3.
