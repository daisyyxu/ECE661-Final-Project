# Member 1 交接：ResNet18 Untargeted Patch

状态：实验完成。结果已与 `outputs/untargeted/results.json` 核对。

## 研究问题

Patch size 如何影响误分类？优化出来的 patch 是否强于单纯遮挡？

## 文件

| 文件 | 内容 |
|---|---|
| `untargeted.py` | 训练、baseline、评估、画图 |
| `member1_untargeted_colab.ipynb` | 在 Colab GPU 上运行（内含脚本副本） |
| `outputs/untargeted/patch_{3,5,7,16}.pt` | 优化后的 patch |
| `outputs/untargeted/results.json` | 指标和运行参数 |
| `outputs/untargeted/asr_vs_size.png` | ASR vs size |
| `outputs/untargeted/patches.png` | 4 个 patch 的可视化 |

复用 `dataset.py`、`patch.py`、`eot.py`，三个文件未修改。

## 设置

| 项目 | 值 |
|---|---|
| 模型 | CIFAR-10 预训练 ResNet18，eval 模式，权重冻结，加载前校验 SHA256 |
| Patch | 方形，3 / 5 / 7 / 16，像素范围 [0,1]，随机初始化 |
| Loss | 最大化真实类别的 cross-entropy |
| 优化 | Adam，lr 0.05，batch 128，每个 size 3000 步，每步后 clamp 到 [0,1] |
| 训练变换 | EOT：随机位置，旋转 ±30°，缩放 0.8–1.2 |
| 训练数据 | CIFAR-10 训练集 |
| 评估数据 | CIFAR-10 测试集 10,000 张 |
| 评估变换 | 原尺寸，不旋转；random（每张图随机位置）和 fixed（右下角） |
| Seed | 661 |
| Baseline | random noise 和训练图随机裁剪，每种 100 个 patch，按图片序号轮流分配 |
| ASR | 原本分类正确的测试图中，贴 patch 后分错的比例 |

## 复现

在项目根目录运行。权重放置方法见 `docs/PRETRAINED_MODELS.md`。

```bash
python untargeted.py --steps 3000 --out outputs/untargeted
python untargeted.py --steps 50 --sizes 7    # 快速检查
```

## 使用 patch（Member 3）

```python
import torch
from patch import apply_patch
from dataset import normalize_for_classifier

patch = torch.load("outputs/untargeted/patch_7.pt", map_location="cpu", weights_only=True)  # [3,7,7]
generator = torch.Generator().manual_seed(661)  # 整个测试集共用一个，按顺序遍历
patched = apply_patch(images, patch, placement="random", generator=generator)  # images: [B,3,32,32], [0,1]
logits = model(normalize_for_classifier(patched))  # 先贴 patch，再 normalize
```

要复现相同的测试位置：batch size 128，测试集不打乱，每个 patch 的评估都用新的 seed 661 generator。

## 结果

Clean accuracy：93.07%（原本分类正确 9307 张）

Random 位置下 optimized patch 的 patched accuracy：3×3 82.17%，5×5 71.86%，7×7 46.98%，16×16 10.38%。

| Size | 位置 | Optimized ASR | Noise ASR | Real ASR |
|---|---|---|---|---|
| 3 | random | 13.31% | 4.38% | 3.00% |
| 3 | fixed | 0.76% | 0.43% | 0.45% |
| 5 | random | 24.67% | 9.04% | 4.54% |
| 5 | fixed | 1.85% | 1.09% | 0.82% |
| 7 | random | 50.81% | 12.82% | 7.68% |
| 7 | fixed | 3.09% | 1.70% | 1.51% |
| 16 | random | 89.46% | 48.47% | 44.11% |
| 16 | fixed | 87.87% | 26.53% | 20.63% |

## 分析

- **Size 越大 ASR 越高**（random）：13.3% → 24.7% → 50.8% → 89.5%。
- **优化强于遮挡**：每个 size 的 optimized 都高于两个 baseline。random 下比 noise 高 8.9、15.6、38.0、41.0 个百分点。
- **16×16 的遮挡作用很大**：noise 48.5%、real 44.1%。
- **右下角固定位置**：3 / 5 / 7 的 ASR 只有 0.8–3.1%；16×16 为 87.9%，接近 random。可能原因是小 patch 在角落很少挡到或干扰主体，尚未单独验证。
- **训练曲线**：单个 batch 的 CE 波动较大；16×16 约 100 步后进入平台，7×7 的后期值在约 2.3–3.0 之间波动。
- **视觉图案**（见 `outputs/untargeted/patches.png`）：颜色高度饱和。接近 0 或 1（差距小于 0.02）的通道值占比为 3×3 100%、5×5 97%、7×7 84%、16×16 59%。3×3 和 5×5 是蓝、品红、红等纯色块；7×7 出现黑白相间区域和右下方蓝色区域；16×16 纹理最细碎，边缘以绿、黄为主。没有看到可辨认的物体形状。

## 注意事项

- 默认 EOT 下 16×16 的 tile 是 30×30，只有 9 个可选位置，跨 size 比较时要说明。
- fixed 指右下角，不代表所有固定位置。
- 每个配置只用了一个 seed，没有报告波动范围。
- 大 patch 的误分类有一部分来自遮挡，应以相对 baseline 的差距来判断。
- 正式结果在 Colab GPU 上运行；课程 TPU 当晚多个区域没有可用资源。
- `.gitignore` 忽略 `*.pt`，提交 patch 需要 `git add -f`。

## 与其他成员对齐

- Member 2：targeted 评估建议使用相同的测试集、放置方式和 seed。
- Member 3：transferability 到 VGG16-BN、DenseNet121；placement 和 shape ablation。
