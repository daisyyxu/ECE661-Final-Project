
# Targeted Adversarial Patch Attacks

## 1. Overview

This component implements targeted adversarial patch attacks on CIFAR-10 using a pretrained ResNet18 classifier. Unlike untargeted attacks, which aim to induce any incorrect prediction, targeted attacks aim to force the classifier to predict a specific target class.

The experiments investigate:

- Targeted attack effectiveness across all 10 CIFAR-10 classes.
- The effect of patch size on attack success rate (ASR).
- Performance under random and fixed patch placement.
- Comparisons with random-noise and real-image patch baselines.
- Differences between targeted and untargeted adversarial patches.
- Transferability of targeted patches to VGG16-BN and DenseNet121.

The implementation reuses the existing dataset preprocessing, patch overlay, Expectation over Transformation (EOT), and pretrained model utilities.

## 2. Implementation

### 2.1 Targeted Patch Optimization

For a given target class, the adversarial patch is optimized by minimizing the cross-entropy loss between the classifier predictions and the desired target label.

During optimization:

1. Initialize a randomly generated RGB patch.
2. Sample training images whose ground-truth labels differ from the target class.
3. Apply random transformations and overlay the patch using EOT.
4. Normalize the patched images using the classifier's required normalization.
5. Compute the cross-entropy loss with respect to the target class.
6. Update the patch using Adam.
7. Clamp patch pixel values to [0, 1].

The pretrained classifier remains frozen throughout optimization. Only the adversarial patch is updated.

A separate universal patch is trained for each combination of target class and patch size.

### 2.2 Shared Components

| File | Purpose |
|---|---|
| `dataset.py` | CIFAR-10 loading and normalization |
| `patch.py` | Differentiable patch overlay |
| `eot.py` | Expectation over Transformation |
| `untargeted.py` | Shared model loading, prediction, and baseline utilities |
| `targeted.py` | Targeted patch optimization and evaluation |
| `targeted_analysis.py` | Result analysis and visualization (pending) |

## 3. Experimental Setup

| Parameter | Setting |
|---|---|
| Source model | Pretrained ResNet18 |
| Dataset | CIFAR-10 |
| Clean test accuracy | 93.07% |
| Test set size | 10,000 |
| Target classes | All 10 CIFAR-10 classes |
| Patch sizes | 3x3, 5x5, 7x7, 16x16 |
| Optimization steps | 3,000 per patch |
| Optimizer | Adam |
| Learning rate | 0.05 |
| Batch size | 128 |
| Random seed | 661 |
| Patch initialization | Random RGB values |
| Patch pixel range | [0, 1] |
| Training placement | Random placement with EOT |
| Evaluation placement | Random and fixed |
| Baseline pool size | 100 |
| Total optimized patches | 40 |

The pretrained model and normalization settings are consistent with the untargeted attack experiments.

See [PRETRAINED_MODELS.md](PRETRAINED_MODELS.md) for model setup and checkpoint instructions.

See [EOT.md](EOT.md) and [PATCH_OVERLAY.md](PATCH_OVERLAY.md) for transformation and overlay details.

### CIFAR-10 Target Classes

| Class ID | Target class |
|---:|---|
| 0 | airplane |
| 1 | automobile |
| 2 | bird |
| 3 | cat |
| 4 | deer |
| 5 | dog |
| 6 | frog |
| 7 | horse |
| 8 | ship |
| 9 | truck |

## 4. Evaluation Metrics

### 4.1 Targeted Attack Success Rate

The primary targeted ASR measures the proportion of test images whose ground-truth labels differ from the target class but are classified as the target class after patch application.

$$
\mathrm{ASR}_{\mathrm{targeted}}
=
\frac{
\sum_i \mathbf{1}(y_i \neq t,\ \hat{y}_i^{\mathrm{patch}} = t)
}{
\sum_i \mathbf{1}(y_i \neq t)
}
$$

where:

- $t$ is the desired target class.
- $y_i$ is the ground-truth label.
- $\hat{y}_i^{\mathrm{patch}}$ is the prediction after patch application.

For the full CIFAR-10 test set, the denominator is 9,000 images for each target class.

### 4.2 Additional Metrics

The implementation also reports:

- **Conditional targeted ASR:** targeted ASR restricted to originally correctly classified images whose ground-truth labels differ from the target class.
- **Untargeted ASR:** proportion of originally correctly classified images that become incorrectly classified after patch application.
- **Clean target rate:** proportion of non-target images already predicted as the target class before patch application.
- **Clean accuracy:** classification accuracy without a patch.
- **Patched accuracy:** classification accuracy after patch application.

The untargeted ASR metric allows comparison with untargeted attacks under a common evaluation definition.

### 4.3 Baseline Comparisons

Each optimized targeted patch is compared against:

| Patch type | Description |
|---|---|
| Optimized | Patch learned through targeted optimization |
| Noise | Random RGB patch |
| Real | Patch cropped from a real CIFAR-10 training image |

All three patch types are evaluated under both random and fixed placement.

The complete experimental design contains:

- 4 patch sizes
- 10 target classes
- 2 evaluation placements
- 3 patch types

This produces 40 optimized patches and 240 evaluation configurations.

The placement comparison evaluates EOT-trained patches under different test-time locations. It does not compare separately trained fixed-location and random-location patches.

## 5. Usage

Run the following commands from the repository root after installing the required dependencies and preparing the pretrained ResNet18 checkpoint.

### 5.1 Install Dependencies

```bash
pip install -r requirements.txt
```

### 5.2 Smoke Test

Run a short experiment to verify the training and evaluation pipeline:

```bash
python -u targeted.py \
    --sizes 7 \
    --targets 3 \
    --steps 50 \
    --eval-limit 1000 \
    --device cuda \
    --log-every 10 \
    --out outputs/targeted_quick
```

The smoke test uses a 7x7 patch targeting the cat class.

Smoke-test results should be stored separately from the full experimental results.

### 5.3 Train a Single Targeted Patch

```bash
python -u targeted.py \
    --sizes 7 \
    --targets 3 \
    --steps 3000 \
    --device cuda \
    --out outputs/targeted
```

This trains and evaluates a 7x7 patch targeting the cat class.

### 5.4 Train All Target Classes at One Patch Size

```bash
python -u targeted.py \
    --sizes 7 \
    --steps 3000 \
    --device cuda \
    --out outputs/targeted
```

When `--targets` is not specified, all 10 target classes are included.

### 5.5 Run the Complete Experiment

```bash
python -u targeted.py \
    --sizes 7 16 3 5 \
    --steps 3000 \
    --device cuda \
    --out outputs/targeted
```

This trains and evaluates all 40 targeted patches.

### 5.6 Resume Interrupted Experiments

The implementation saves patch tensors, training histories, and evaluation results incrementally.

To resume an interrupted experiment, use the same output directory and experimental settings.

For example:

```bash
python -u targeted.py \
    --sizes 5 \
    --steps 3000 \
    --device cuda \
    --out outputs/targeted
```

Previously completed patches and evaluation results are reused rather than retrained.

An interrupted patch without a saved tensor must restart its optimization from step 1. Intermediate optimizer states are not currently checkpointed.

For Google Colab experiments, a persistent Google Drive directory can be supplied through the `--out` argument.

## 6. Saved Outputs

All full experimental outputs are stored under:

```text
outputs/targeted/
```

### Output Files

| File | Description |
|---|---|
| `patch_{target_name}_{size}.pt` | Optimized adversarial patch tensor |
| `history_{target_name}_{size}.csv` | Training loss and batch ASR history |
| `asr_summary.csv` | Evaluation results in tabular format |
| `results.json` | Experimental settings and evaluation records |

For example:

```text
outputs/targeted/
    patch_cat_7.pt
    history_cat_7.csv
    patch_airplane_16.pt
    history_airplane_16.csv
    asr_summary.csv
    results.json
```

### Patch Tensor Format

Each saved patch is a PyTorch tensor with:

- Shape: `[3, size, size]`
- Channel order: RGB
- Pixel range: [0, 1]
- Source model: ResNet18
- Attack objective: targeted

The patch tensors contain raw pixel values rather than normalized classifier inputs.

### Evaluation Results

The `asr_summary.csv` file includes the following fields:

| Column | Description |
|---|---|
| `model` | Source classifier |
| `size` | Patch side length |
| `target_class` | Integer target class ID |
| `target_name` | Target class name |
| `placement` | Random or fixed placement |
| `kind` | Optimized, noise, or real |
| `asr` | Targeted attack success rate |
| `conditional_asr` | Conditional targeted ASR |
| `untargeted_asr` | Untargeted attack success rate |
| `clean_target_rate` | Clean prediction rate for the target class |
| `clean_acc` | Clean classification accuracy |
| `patched_acc` | Patched classification accuracy |
| `n_non_target` | Number of non-target test images |
| `n_correct_non_target` | Number of originally correct non-target images |
| `n_success` | Number of successful targeted predictions |

Accuracy and ASR values are stored as proportions between 0 and 1.

## 7. Integration with Transferability Experiments

The trained ResNet18 targeted patches can be directly reused for cross-model transferability evaluation on VGG16-BN and DenseNet121.

No additional patch optimization is required for transferability evaluation.

### 7.1 Access the Targeted Attack Branch

```bash
git fetch origin
```

To retrieve the targeted output files into an existing working branch:

```bash
git restore \
    --source=origin/member2-targeted \
    -- outputs/targeted/
```

Run this command only if it will not overwrite existing local changes in the targeted output directory.

### 7.2 Load a Trained Patch

```python
import torch

patch = torch.load(
    "outputs/targeted/patch_cat_7.pt",
    map_location="cpu",
    weights_only=True
)

print(patch.shape)
```

Expected shape:

```text
torch.Size([3, 7, 7])
```

This patch targets class 3 (cat).

### 7.3 Transferability Evaluation

For each destination classifier:

1. Load the pretrained destination model.
2. Load the existing ResNet18 targeted patch.
3. Apply the patch to raw CIFAR-10 test images.
4. Normalize the patched images using the destination classifier's required normalization.
5. Generate predictions without updating the classifier or patch.
6. Calculate targeted ASR using the corresponding target class.
7. Compare the results against the source-model ASR in `asr_summary.csv`.

For consistent cross-model comparisons, use the same test images, patch placement protocol, random seed, and targeted ASR definition.

The target class is determined by the patch filename and the CIFAR-10 class mapping in Section 3.

## 8. Current Experimental Progress

The targeted attack implementation has passed both a short smoke test and full 3,000-step training validation.

The clean ResNet18 test accuracy is 93.07%, consistent with the untargeted attack experiments.

### Training Status

| Patch size | Completed | Remaining |
|---|---:|---:|
| 3x3 | 10 | 0 |
| 5x5 | 2 | 8 |
| 7x7 | 10 | 0 |
| 16x16 | 10 | 0 |
| **Total** | **32** | **8** |

The current repository contains:

- 32 optimized targeted patch tensors.
- 32 training history files.
- 192 evaluation configurations.

For the 5x5 patch size, the airplane and automobile target classes are complete. The remaining eight target classes are pending due to Colab GPU usage limits.

All completed patches are available for downstream transferability experiments.

### Preliminary Results

Selected targeted ASR results under random placement:

| Target class | Patch size | Optimized ASR |
|---|---|---:|
| airplane | 7x7 | 17.87% |
| airplane | 16x16 | 99.38% |
| automobile | 3x3 | 1.78% |
| automobile | 5x5 | 8.56% |
| automobile | 7x7 | 22.82% |
| automobile | 16x16 | 99.11% |
| cat | 7x7 | 47.36% |

Preliminary observations suggest that larger patches can achieve substantially higher targeted ASR and that attack effectiveness varies across target classes.

The optimized 7x7 cat patch achieves a random-placement targeted ASR of 47.36%, compared with 4.33% for random-noise patches and 3.26% for real-image patches.

A substantial difference between random and fixed placement has also been observed. The placement implementation and complete experimental results will be examined before drawing final conclusions.

These results are preliminary and do not represent the complete experimental analysis.

## 9. Remaining Work

- [x] Implement targeted patch optimization.
- [x] Integrate existing EOT and patch overlay utilities.
- [x] Implement targeted ASR and additional evaluation metrics.
- [x] Implement noise and real-image baseline comparisons.
- [x] Verify clean classifier accuracy.
- [x] Complete smoke test and full-training validation.
- [x] Complete all 3x3, 7x7, and 16x16 targeted patches.
- [x] Publish completed patches for transferability experiments.
- [ ] Complete the remaining eight 5x5 targeted patches.
- [ ] Verify all 40 patches and 240 evaluation configurations.
- [ ] Finalize the analysis and visualization script.
- [ ] Generate targeted ASR heatmaps and patch-size comparisons.
- [ ] Compare targeted and untargeted attack effectiveness.
- [ ] Analyze visual characteristics of optimized patches.
- [ ] Publish the final experiment notebook and results.

## 10. Related Documentation

- [Untargeted Attacks](UNTARGETED.md)
- [Expectation over Transformation](EOT.md)
- [Patch Overlay](PATCH_OVERLAY.md)
- [Pretrained Models](PRETRAINED_MODELS.md)

Implementation branch: `member2-targeted`
