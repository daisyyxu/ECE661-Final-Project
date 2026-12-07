# Targeted Transferability Evaluation

`targeted_transfer.py` evaluates Member 2's 40 ResNet18 targeted patches on the
adopted CIFAR-10 VGG16-BN and DenseNet121. It performs inference only. No patch
or classifier is optimized, and existing Targeted/Untargeted/Ablation evidence
is left unchanged.

## Inputs and shared interfaces

The input manifest [`TARGETED_TRANSFER_INPUTS.json`](TARGETED_TRANSFER_INPUTS.json)
pins Member 2 revision `7dbb593ee74f947938697c7790f89f374b497070`, all 40 tensors,
40 training histories, source code, CSV/JSON, and shared module hashes. The branch
also integrates the existing Member 3 Transferability and Ablation branches
without changing their files.

The source files are [`targeted.py`](../targeted.py),
[`source results`](../outputs/targeted/results.json), and
[`source CSV`](../outputs/targeted/asr_summary.csv). All 40 histories end at
3,000 steps, and the source results contain all 240 distinct configurations.
The source documentation's 32-patch progress table is stale. Its final JSON
`settings.sizes=[5]` and `targets=[2,...,9]` describe the last resumed invocation,
not the accumulated 40-patch experiment. Completeness is checked from files and
Cartesian record keys, independently of those resumed arguments.

Reuse includes:

- `transfer.py`: strict hash-verified model loading, fingerprints, baseline
  construction/provenance, and real-image pixel/placement protocol checks.
- `untargeted.predict()`: unchanged overlay, normalization and prediction flow;
  Member 2 imports exactly this function.
- `targeted.targeted_score()`: its unchanged function definition is extracted
  through Python AST, without executing the training entry point or importing
  pandas, which is only needed by the source training/export code.
- `dataset.py`, `patch.py`, `eot.py`, and vendored classifiers: unmodified.

Restore existing data/weights according to
[`PRETRAINED_MODELS.md`](PRETRAINED_MODELS.md). This evaluator never downloads
datasets or weights. Input hashes must match the manifest.

## Two distinct targeted ASRs

The primary CSV fields `ASR Numerator`, `ASR Denominator`, and
`Targeted ASR (%)` match Member 2:

```text
numerator   = count(true_label != target AND patched_prediction == target)
denominator = count(true_label != target) = 9000
```

This metric includes images that were already misclassified on clean inputs.
`Clean Target Rate (%)` reports the clean non-target-to-target prediction rate.

The additional `Conditional ASR Numerator`, `Conditional ASR Denominator`, and
`Conditional Targeted ASR (%)` implement the requested clean-correct convention,
which Member 2 already provides as `conditional_asr`:

```text
eligible    = clean_prediction == true_label AND true_label != target
numerator   = count(eligible AND patched_prediction == target)
denominator = count(eligible)
```

Each destination model uses its own clean prediction vector. Its conditional
denominator also varies with the target class. True target-class images are
excluded from both definitions. CSV values are percentages; integer counts are
authoritative. Source float32 conditional rates are checked against those counts.

## Evaluation and baselines

- Full 10,000-image test set, sequential order, batch 128, final batch 16 kept.
- Square RGB `[3,S,S]` patches for sizes 3,5,7,16, finite float32 in [0,1].
- Original size, no test-time rotation/scaling. Source training used EOT, while
  its published evaluation used `predict()` without EOT; these are distinct.
- Overlay raw pixels first, then normalize exactly once with mean
  `(0.4914,0.4822,0.4465)`, std `(0.2471,0.2435,0.2616)`.
- Fixed placement is bottom-right `(32-S,32-S)`.
- Each complete random evaluation creates a fresh **CPU** generator with seed
  661. Each batch draws `torch.randint(33-S,(B,2))`; the stream advances across
  all 79 batches. This is the source sampler, not Ablation's uniform replay map.
- Noise pools: 100 CPU `torch.rand(100,3,S,S)` tensors, seed `661+S`.
- Real pools: `untargeted.real_patches()` on the full unaugmented 50,000-image
  training dataset, seed `661+S`. Source training's target-class exclusion is
  not applied to baseline generation. Training indices/crop coordinates are saved.
- Pool assignment is global test-image index modulo 100. Pools and placements
  are shared across target classes and destination models at a given size.

Original baseline tensors/hashes were not saved, so bitwise equality to those
historical tensors cannot be independently certified. This run records all
regenerated pool hashes/provenance, requires CPU/experiment-environment hashes
to agree, and reevaluates all 240 ResNet18 source configurations.

There are **480 individual transfer rows**: 2 models x 10 targets x 4 sizes x
2 placements x 3 patch types. Following Member 2, target-independent baseline
predictions are reused across classes. Thus there are 192 distinct destination
patch-inference conditions (160 optimized, 32 baseline), each covering all
10,000 images. One optimized full-test condition per model is independently
repeated to verify seed/ordering reproducibility. No test subset is used.

Baseline count identities are also checked: summing non-target successes across
the 10 targets counts every incorrect prediction exactly once; summing
conditional denominators gives nine times that model's clean-correct count.

## Summaries and figures

`targeted_transfer_asr.csv` contains individual results, not averaged rows.
`targeted_transfer_summary.csv` groups by destination model, size, placement and
patch type, explicitly averaging over **10 target classes**.
`targeted_transfer_target_summary.csv` groups by destination model, target class,
placement and patch type, explicitly averaging over **four sizes**. JSON also
provides model/placement/type summaries over all 40 class-size configurations.

Every summary distinguishes equal-weight **macro** mean of ASRs from **micro**
sum(numerators)/sum(denominators). For the primary metric all class denominators
are 9000, so the two coincide; conditional denominators differ. Pooled counts
refer to configuration-image pairs, with the same test images reused across
classes. They are not additional independent test samples.

All three requested figures display the **Member 2 primary metric**, clearly
separated from the conditional columns:

- `targeted_transfer_heatmap.png`: optimized individual class/size results,
  with separate destination/placement panels.
- `targeted_transfer_vs_size.png`: class-macro optimized/noise/real curves.
- `targeted_transfer_comparison.png`: class-macro optimized source rerun versus
  destination results, with separate placement panels.

## Reproduction

Use a fresh output directory to protect existing results. Run from the project
root with local CIFAR-10 and adopted checkpoints already restored:

```bash
.venv/bin/python test_targeted_transfer.py
.venv/bin/python targeted_transfer.py --prepare-cpu \
  --out outputs/targeted_transferability_retest

# Select an available GPU; the recorded allocation is saved with the results.
ECE661_EVAL_GPU=0
CUDA_VISIBLE_DEVICES=$ECE661_EVAL_GPU conda run --no-capture-output -n ece661 \
  python test_targeted_transfer.py \
  --log outputs/targeted_transferability_retest/unit_tests_gpu_env.log
CUDA_VISIBLE_DEVICES=$ECE661_EVAL_GPU conda run --no-capture-output -n ece661 \
  python targeted_transfer.py --phase source --device cuda --threads 4 \
  --out outputs/targeted_transferability_retest

# Inspect source_reproduction.json before the destination phase.
CUDA_VISIBLE_DEVICES=$ECE661_EVAL_GPU conda run --no-capture-output -n ece661 \
  python targeted_transfer.py --phase transfer --device cuda --threads 4 \
  --out outputs/targeted_transferability_retest
```

CPU preparation saves full clean predictions/logits for all three models,
source validation, and baseline/data fingerprints. GPU clean logits are checked
against CPU with a maximum absolute tolerance of 1e-3; any class-prediction
differences are explicitly counted. All destination denominators use the actual
experiment-environment predictions. Models must remain frozen/eval; state and
all input tensor/file hashes are checked after evaluation. Mixed precision and
TF32 are disabled. The CPU reference contains only derived predictions/logits,
not raw images or classifier parameters.

The transfer phase requires all source counts to match by default. If a source
numerical discrepancy is investigated, the optional `--allow-source-difference`
override is recorded in JSON; it does not relabel mismatches as reproduction.

## Limitations

One source patch per class/size and one placement seed are used, without variance
or confidence intervals. Historical source runs were resumed across accelerator
environments; no historical baseline tensor hashes exist. Primary and conditional
ASR must not be mixed. Equal aggregate rates need not identify the same affected
images. Large-patch occlusion is assessed through both baselines. These are direct
transfers of source patches, not optimized destination attacks, and they do not
establish robustness against adaptive destination-specific optimization.

## Measured source preflight (2026-12-06)

Fresh CPU evaluation on all 10,000 test images gave VGG16-BN 9,400/10,000
(94.00%), DenseNet121 9,406/10,000 (94.06%), and ResNet18 9,307/10,000
(93.07%). The CPU environment was Python 3.11.17, PyTorch 2.15.0+cpu and
TorchVision 0.29.2+cpu. These are CPU reference measurements, not destination
GPU transfer results.

The source rerun used the existing `ece661` environment: Python 3.11.17,
PyTorch 2.5.1+cu124, TorchVision 0.20.1+cu124 and an NVIDIA RTX 3090. Its clean
ResNet18 predictions matched the CPU reference on every test image; maximum
absolute logit difference was 9.5367431640625e-06. Source evaluation completed
97 full patched inference passes, including an identical seed replay, in
151.26 seconds.

Both targeted ASR definitions reproduced the published integer numerators and
denominators for **all 240 source configurations**. Across all compared metrics,
239/240 configurations matched. The sole difference was the 3x3 optimized frog
patch with random placement: patched accuracy was 8,271/10,000 (82.71%), versus
the published 8,270/10,000 (82.70%). Its primary ASR remained 9/9,000 and its
conditional ASR remained 2/8,364. Original per-image predictions were not
published, so the precise historical cause cannot be established.

The destination phase explicitly uses `--allow-source-difference` after this
review. `transfer_execution.json` records the actual argument list and the
specific discrepancy; it does not describe the source rerun as an exact match
for every metric. Existing source results are retained unchanged.

## Measured destination results (2026-12-06)

All **480/480** destination metric configurations completed, each using the
complete 10,000-image test set. The 192 distinct patched-input/model conditions
plus two independent full-test replays required 194 full patched inference
passes. Both replays produced identical predictions. Eight unit tests passed in
each of the CPU and GPU Python environments.

| Model | Clean correct / test images | Clean accuracy | CPU/GPU clean prediction differences |
| --- | --- | --- | --- |
| VGG16-BN | 9400/10,000 | 94.00% | 0 |
| DenseNet121 | 9406/10,000 | 94.06% | 0 |

Destination inference used the existing `ece661` GPU environment documented
above, physical GPU 7 (logical `cuda:0`), batch 128 and four CPU threads, with
AMP/TF32 disabled. No packages were installed or downgraded. Full-clean maximum
absolute CPU/GPU logit differences were 2.1696090698242188e-05 for VGG16-BN and
1.1563301086425781e-05 for DenseNet121. Strict weight loading returned no missing
or unexpected keys. All classifier parameters and buffers, all 40 patches,
all baseline pools and all pinned input files remained unchanged.

The following tables are **macro averages across 10 target classes**, in percent.
They are not individual target-class measurements. Optimized, noise and real
columns use the Member 2 primary definition (denominator 9,000 per class);
conditional columns use each destination's clean-correct non-target subset.

### VGG16-BN

| Size | Placement | Optimized ASR | Noise ASR | Real ASR | Optimized conditional ASR |
| --- | --- | --- | --- | --- | --- |
| 3 | random | 2.0911 | 0.9767 | 0.8533 | 1.5958 |
| 3 | fixed | 0.7033 | 0.6867 | 0.6844 | 0.0789 |
| 5 | random | 3.9122 | 1.3300 | 0.9456 | 3.4334 |
| 5 | fixed | 0.7878 | 0.7356 | 0.6978 | 0.1981 |
| 7 | random | 11.2900 | 1.6100 | 1.2211 | 10.7074 |
| 7 | fixed | 1.0733 | 0.7678 | 0.7444 | 0.5193 |
| 16 | random | 76.9467 | 5.2756 | 4.7689 | 76.5328 |
| 16 | fixed | 42.5644 | 3.2033 | 2.5944 | 41.5022 |

### DenseNet121

| Size | Placement | Optimized ASR | Noise ASR | Real ASR | Optimized conditional ASR |
| --- | --- | --- | --- | --- | --- |
| 3 | random | 1.4222 | 0.9156 | 0.8156 | 0.9455 |
| 3 | fixed | 0.6800 | 0.6722 | 0.6711 | 0.0554 |
| 5 | random | 2.6267 | 1.2911 | 0.9322 | 2.1214 |
| 5 | fixed | 0.7378 | 0.7011 | 0.6878 | 0.1354 |
| 7 | random | 6.5878 | 1.5822 | 1.1867 | 5.9910 |
| 7 | fixed | 1.0178 | 0.7644 | 0.7244 | 0.4096 |
| 16 | random | 59.9522 | 5.4433 | 5.0744 | 59.5051 |
| 16 | fixed | 31.9478 | 2.3189 | 2.4333 | 30.8242 |

### Comparison with the source model

The source values below are the actual ResNet18 rerun; all primary and
conditional source ASR integer counts matched the published source results.

| Size | Placement | ResNet18 source ASR | VGG16-BN transfer ASR | DenseNet121 transfer ASR |
| --- | --- | --- | --- | --- |
| 3 | random | 2.3056 | 2.0911 | 1.4222 |
| 3 | fixed | 0.7989 | 0.7033 | 0.6800 |
| 5 | random | 6.6700 | 3.9122 | 2.6267 |
| 5 | fixed | 0.9267 | 0.7878 | 0.7378 |
| 7 | random | 20.0700 | 11.2900 | 6.5878 |
| 7 | fixed | 1.4500 | 1.0733 | 1.0178 |
| 16 | random | 98.3578 | 76.9467 | 59.9522 |
| 16 | fixed | 83.5811 | 42.5644 | 31.9478 |

In these macro results, optimized patches exceed both baselines for every
model/size/placement combination. Transfer is strongest at 16x16; fixed
bottom-right transfer is weaker on average than random placement. Individual
classes can behave differently and need not improve monotonically with size:
for example, VGG16-BN's random cat target is 52.6778% at 7x7 but 44.8222% at
16x16. The individual CSV/heatmap should be used for class-specific conclusions.
No destination optimization was performed.

### Runtime, commands and artifacts

The measured phase durations were CPU preparation **81.27 s**, source
reproduction **151.26 s**, and destination transfer **255.30 s** (4.26 minutes).
The sum is **487.83 s** (8.13 minutes); it excludes manual waiting, authorization,
and separate unit-test invocations. GPU allocation was shared, not exclusive.

Actual experiment commands, run from the server project root:

```bash
.venv/bin/python test_targeted_transfer.py
.venv/bin/python targeted_transfer.py --prepare-cpu --threads 4

CUDA_VISIBLE_DEVICES=7 conda run --no-capture-output -n ece661 \
  python test_targeted_transfer.py \
  --log outputs/targeted_transferability/unit_tests_gpu_env.log
CUDA_VISIBLE_DEVICES=7 conda run --no-capture-output -n ece661 \
  python targeted_transfer.py --phase source --device cuda --threads 4
CUDA_VISIBLE_DEVICES=7 conda run --no-capture-output -n ece661 \
  python targeted_transfer.py --phase transfer --device cuda --threads 4 \
  --allow-source-difference
```

The runner invoked the `ece661` interpreter directly rather than using the
`conda run` wrapper; the environment and arguments above are equivalent.
[`transfer_execution.json`](../outputs/targeted_transferability/transfer_execution.json)
records the exact invocation and reviewed source discrepancy. The first line
of `test.log` omits the optional override, while that execution record and the
results JSON explicitly retain it.

Saved evidence in [`outputs/targeted_transferability/`](../outputs/targeted_transferability/):

- [`targeted_transfer_asr.csv`](../outputs/targeted_transferability/targeted_transfer_asr.csv): all 480 individual rows with both exact-count metrics and clean/patched accuracies.
- [`targeted_transfer_results.json`](../outputs/targeted_transferability/targeted_transfer_results.json): complete rows, summaries, model/input/baseline hashes, provenance, environment and validations.
- [`targeted_transfer_summary.csv`](../outputs/targeted_transferability/targeted_transfer_summary.csv): 48 groups averaged across 10 targets; [`targeted_transfer_target_summary.csv`](../outputs/targeted_transferability/targeted_transfer_target_summary.csv): 120 groups averaged across four sizes.
- Three requested PNG figures: [`heatmap`](../outputs/targeted_transferability/targeted_transfer_heatmap.png), [`size/baseline curves`](../outputs/targeted_transferability/targeted_transfer_vs_size.png), and [`source comparison`](../outputs/targeted_transferability/targeted_transfer_comparison.png).
- `source_reproduction.json`/`.log`, `cpu_reference.json`/`.log`/`.pt`, `gpu_allocation.json`, `transfer_execution.json`, both unit-test logs and `test.log`.

The `.pt` reference stores only derived 10,000x10 logits and prediction vectors;
it contains neither CIFAR-10 images nor classifier weights. Original Member 2
baseline tensors were unavailable, so exact historical pixel equality remains
unverifiable despite all source ASR counts reproducing. One seed and one source
patch per target/size remain the principal statistical limitations.
