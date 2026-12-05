"""Member 1: untargeted adversarial patches on ResNet18, with baselines.

Reuses dataset.py, patch.py and eot.py unchanged. Patch geometry runs on CPU
and only the classifier runs on the accelerator (TPU/GPU), so the team's patch
code needs no XLA changes; gradients flow back across the device transfer.

    python untargeted.py --steps 50 --sizes 7          # quick check
    python untargeted.py --steps 3000 --out /mnt/group/anna/untargeted
"""
from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from compatibility.vendor.PyTorch_CIFAR10.cifar10_models.resnet import resnet18
from dataset import create_dataloaders, normalize_for_classifier
from eot import apply_eot
from patch import PATCH_SIZES, apply_patch

WEIGHTS = Path(__file__).parent / "compatibility/vendor/PyTorch_CIFAR10/cifar10_models/state_dicts/resnet18.pt"
SHA256 = "72d30ca70e7d54e24a26628113604c40bc872eb8dc7a44f50ec58c3a1400f1b0"


def get_device(name):
    if name in ("auto", "xla"):
        try:
            import torch_xla
            import torch_xla.core.xla_model as xm
            return xm.xla_device(), torch_xla.sync
        except ImportError:
            if name == "xla":
                raise
    if name == "auto":
        name = "cuda" if torch.cuda.is_available() else "cpu"
    return torch.device(name), lambda: None


def load_resnet18(path, device):
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != SHA256:
        raise ValueError(f"Unexpected checkpoint hash for {path}: {digest}")
    model = resnet18(pretrained=False)
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True), strict=True)
    return model.to(device).eval().requires_grad_(False)


def train_patch(model, loader, size, args, device, sync):
    """Maximize cross-entropy on the true label over random EOT transforms."""
    torch.manual_seed(args.seed + size)
    generator = torch.Generator().manual_seed(args.seed + size)
    patch = torch.rand(3, size, size, requires_grad=True)
    optimizer = torch.optim.Adam([patch], lr=args.lr)
    step, start = 0, time.time()
    while step < args.steps:
        for images, labels in loader:
            patched = apply_eot(images, patch, generator=generator)
            logits = model(normalize_for_classifier(patched.to(device)))
            loss = -F.cross_entropy(logits, labels.to(device))
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            with torch.no_grad():
                patch.clamp_(0, 1)
            sync()
            step += 1
            if step == 1 or step % args.log_every == 0 or step == args.steps:
                print(f"size {size} step {step}/{args.steps} CE {-loss.item():.3f} "
                      f"({(time.time() - start) / step:.3f}s/step)", flush=True)
            if step == args.steps:
                break
    return patch.detach()


@torch.no_grad()
def predict(model, loader, device, sync, patch=None, placement="random", seed=0, limit=None):
    """Predictions at nominal size, no rotation. patch: None, [3,S,S], or a pool [N,3,S,S].

    The same seed gives every patch of one size identical test positions.
    A pool assigns patch (image index mod N) to each image.
    """
    generator = torch.Generator().manual_seed(seed) if placement == "random" else None
    predictions, labels, seen = [], [], 0
    for images, target in loader:
        if limit:
            images, target = images[:limit - seen], target[:limit - seen]
        if patch is not None:
            current = patch if patch.ndim == 3 else patch[(torch.arange(len(images)) + seen) % len(patch)]
            images = apply_patch(images, current, placement=placement, generator=generator)
        logits = model(normalize_for_classifier(images.to(device)))
        sync()
        predictions.append(logits.argmax(1).cpu())
        labels.append(target)
        seen += len(target)
        if limit and seen >= limit:
            break
    return torch.cat(predictions), torch.cat(labels)


def score(clean, patched, labels):
    """Untargeted ASR: share of originally correct images that become wrong."""
    correct = clean == labels
    return {"asr": (patched[correct] != labels[correct]).float().mean().item(),
            "clean_acc": correct.float().mean().item(),
            "patched_acc": (patched == labels).float().mean().item(),
            "n_originally_correct": int(correct.sum())}


def real_patches(dataset, size, count, seed):
    """Random S x S crops taken from random training images."""
    generator = torch.Generator().manual_seed(seed)
    crops = []
    for index in torch.randint(len(dataset), (count,), generator=generator).tolist():
        top, left = torch.randint(33 - size, (2,), generator=generator).tolist()
        crops.append(dataset[index][0][:, top:top + size, left:left + size])
    return torch.stack(crops)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sizes", type=int, nargs="+", default=list(PATCH_SIZES), choices=PATCH_SIZES)
    parser.add_argument("--steps", type=int, default=3000)
    parser.add_argument("--lr", type=float, default=0.05)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--seed", type=int, default=661)
    parser.add_argument("--log-every", type=int, default=100)
    parser.add_argument("--baseline-pool", type=int, default=100, help="number of noise / real patches")
    parser.add_argument("--eval-limit", type=int, help="evaluate fewer test images (quick check only)")
    parser.add_argument("--device", default="auto", choices=("auto", "xla", "cuda", "cpu"))
    parser.add_argument("--weights", type=Path, default=WEIGHTS)
    parser.add_argument("--data", default="data")
    parser.add_argument("--out", type=Path, default=Path("outputs/untargeted"))
    args = parser.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    device, sync = get_device(args.device)
    print("device:", device, flush=True)
    model = load_resnet18(args.weights, device)
    loaders = create_dataloaders(args.data, batch_size=args.batch_size)
    # A fixed shuffle seed and a constant batch shape (XLA recompiles on new shapes).
    train = torch.utils.data.DataLoader(
        loaders.patch_optimization.dataset, batch_size=args.batch_size, shuffle=True, drop_last=True,
        generator=torch.Generator().manual_seed(args.seed))
    test = loaders.test_evaluation

    def run(patch, placement):
        return predict(model, test, device, sync, patch, placement, args.seed, args.eval_limit)

    clean, labels = run(None, "random")
    print(f"clean accuracy: {(clean == labels).float().mean().item():.4f}", flush=True)
    results = {}
    for size in args.sizes:
        optimized = train_patch(model, train, size, args, device, sync)
        torch.save(optimized, args.out / f"patch_{size}.pt")
        noise = torch.rand(args.baseline_pool, 3, size, size,
                           generator=torch.Generator().manual_seed(args.seed + size))
        real = real_patches(loaders.patch_optimization.dataset, size, args.baseline_pool, args.seed + size)
        results[size] = {}
        for placement in ("random", "fixed"):
            results[size][placement] = {
                kind: score(clean, run(patch, placement)[0], labels)
                for kind, patch in (("optimized", optimized), ("noise", noise), ("real", real))}
            print(size, placement, {k: round(v["asr"], 4) for k, v in results[size][placement].items()}, flush=True)
        settings = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
        (args.out / "results.json").write_text(json.dumps({"settings": settings, "results": results}, indent=2))
        plot(results, args.out)


def plot(results, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    sizes = list(results)
    figure, axes = plt.subplots(1, 2, figsize=(9, 3.5), sharey=True)
    for axis, placement in zip(axes, ("random", "fixed")):
        for kind in ("optimized", "noise", "real"):
            axis.plot(sizes, [results[s][placement][kind]["asr"] for s in sizes], "o-", label=kind)
        axis.set(title=f"{placement} test placement", xlabel="patch size", xticks=sizes)
        axis.grid(alpha=0.3)
    axes[0].set_ylabel("untargeted ASR")
    axes[0].legend()
    figure.tight_layout()
    figure.savefig(out / "asr_vs_size.png", dpi=150)
    plt.close(figure)


if __name__ == "__main__":
    main()
