
"""Member 2: targeted adversarial patches on ResNet18."""

import argparse
import json
import time
from pathlib import Path

import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset

from dataset import (
    CIFAR10_CLASSES,
    create_dataloaders,
    normalize_for_classifier
)
from patch import PATCH_SIZES
from eot import apply_eot

from untargeted import (
    WEIGHTS,
    get_device,
    load_resnet18,
    predict,
    real_patches
)


def create_target_loader(dataset, target_class, batch_size, seed):
    """Exclude training images belonging to the target class."""

    indices = [
        i for i, label in enumerate(dataset.targets)
        if label != target_class
    ]

    return DataLoader(
        Subset(dataset, indices),
        batch_size=batch_size,
        shuffle=True,
        drop_last=True,
        generator=torch.Generator().manual_seed(seed)
    )


def targeted_loss(logits, target_class):
    """Minimize cross-entropy for the specified target class."""

    targets = torch.full(
        (logits.size(0),),
        target_class,
        dtype=torch.long,
        device=logits.device
    )

    return F.cross_entropy(logits, targets)


def train_targeted_patch(
    model, loader, size, target_class, args, device, sync
):
    """Optimize a universal targeted patch using EOT."""

    seed = args.seed + size
    torch.manual_seed(seed)

    generator = torch.Generator().manual_seed(seed)

    patch = torch.rand(
        3, size, size,
        requires_grad=True
    )

    optimizer = torch.optim.Adam([patch], lr=args.lr)

    step = 0
    start = time.time()
    history = []

    while step < args.steps:

        for images, _ in loader:

            # Apply EOT in raw pixel space on CPU.
            patched = apply_eot(
                images, patch, generator=generator
            )

            # Transfer to GPU and normalize before classification.
            logits = model(
                normalize_for_classifier(patched.to(device))
            )

            loss = targeted_loss(logits, target_class)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            with torch.no_grad():
                patch.clamp_(0, 1)

            sync()
            step += 1

            if (
                step == 1
                or step % args.log_every == 0
                or step == args.steps
            ):
                batch_asr = (
                    logits.argmax(dim=1) == target_class
                ).float().mean().item()

                history.append({
                    "step": step,
                    "loss": loss.item(),
                    "batch_asr": batch_asr
                })

                elapsed = (time.time() - start) / step

                print(
                    f"{CIFAR10_CLASSES[target_class]} | "
                    f"size {size} | "
                    f"step {step}/{args.steps} | "
                    f"loss {loss.item():.4f} | "
                    f"batch ASR {batch_asr:.2%} | "
                    f"{elapsed:.3f}s/step",
                    flush=True
                )

            if step == args.steps:
                break

    return patch.detach().cpu(), history


def targeted_score(clean, patched, labels, target_class):
    """Evaluate targeted attack success and classification accuracy."""

    non_target = labels != target_class
    correct = clean == labels
    correct_non_target = correct & non_target

    success = non_target & (patched == target_class)

    return {
        "asr": success.sum().item() / non_target.sum().item(),

        "conditional_asr": (
            (patched[correct_non_target] == target_class)
            .float().mean().item()
        ),

        "untargeted_asr": (
            (patched[correct] != labels[correct])
            .float().mean().item()
        ),

        "clean_target_rate": (
            (clean[non_target] == target_class)
            .float().mean().item()
        ),

        "clean_acc": correct.float().mean().item(),

        "patched_acc": (
            (patched == labels).float().mean().item()
        ),

        "n_non_target": int(non_target.sum()),

        "n_correct_non_target": int(correct_non_target.sum()),

        "n_success": int(success.sum())
    }


def save_results(records, args):
    """Save results after each completed patch."""

    settings = {
        key: str(value) if isinstance(value, Path) else value
        for key, value in vars(args).items()
    }

    results = {
        "settings": settings,
        "results": records
    }

    path = args.out / "results.json"
    temporary = args.out / "results.tmp"

    temporary.write_text(json.dumps(results, indent=2))
    temporary.replace(path)

    pd.DataFrame(records).to_csv(
        args.out / "asr_summary.csv",
        index=False
    )


def main():

    parser = argparse.ArgumentParser(description=__doc__)

    parser.add_argument(
        "--sizes", type=int, nargs="+",
        default=list(PATCH_SIZES),
        choices=PATCH_SIZES
    )

    parser.add_argument(
        "--targets", type=int, nargs="+",
        default=list(range(10)),
        choices=range(10)
    )

    parser.add_argument("--steps", type=int, default=3000)
    parser.add_argument("--lr", type=float, default=0.05)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--seed", type=int, default=661)
    parser.add_argument("--log-every", type=int, default=100)
    parser.add_argument("--baseline-pool", type=int, default=100)
    parser.add_argument("--eval-limit", type=int, default=None)

    parser.add_argument(
        "--device", default="auto",
        choices=("auto", "xla", "cuda", "cpu")
    )

    parser.add_argument("--weights", type=Path, default=WEIGHTS)
    parser.add_argument("--data", default="data")

    parser.add_argument(
        "--out", type=Path,
        default=Path("outputs/targeted")
    )

    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    device, sync = get_device(args.device)

    print("Device:", device, flush=True)

    model = load_resnet18(args.weights, device)

    loaders = create_dataloaders(
        args.data,
        batch_size=args.batch_size
    )

    train_dataset = loaders.patch_optimization.dataset
    test_loader = loaders.test_evaluation

    def evaluate(patch=None, placement="random"):

        return predict(
            model,
            test_loader,
            device,
            sync,
            patch=patch,
            placement=placement,
            seed=args.seed,
            limit=args.eval_limit
        )

    clean, labels = evaluate()

    print(
        f"Clean accuracy: "
        f"{(clean == labels).float().mean().item():.2%}",
        flush=True
    )

    records = []
    results_path = args.out / "results.json"

    # Resume previously completed experiments.
    if results_path.exists():

        previous = json.loads(results_path.read_text())

        for key in [
            "steps", "lr", "batch_size",
            "seed", "baseline_pool", "eval_limit"
        ]:
            if previous["settings"][key] != getattr(args, key):
                raise ValueError(
                    f"Previous run used a different {key}. "
                    "Use a separate output directory."
                )

        records = previous["results"]

    completed = {
        (r["size"], r["target_class"], r["placement"], r["kind"])
        for r in records
    }

    for size in args.sizes:

        # Use the same baseline construction as Member 1.
        noise = torch.rand(
            args.baseline_pool, 3, size, size,
            generator=torch.Generator().manual_seed(args.seed + size)
        )

        real = real_patches(
            train_dataset,
            size,
            args.baseline_pool,
            args.seed + size
        )

        baseline_predictions = {}

        for placement in ("random", "fixed"):

            for kind, patch in (("noise", noise), ("real", real)):

                predictions, current_labels = evaluate(
                    patch, placement
                )

                assert torch.equal(labels, current_labels)

                baseline_predictions[(placement, kind)] = predictions

        for target_class in args.targets:

            name = CIFAR10_CLASSES[target_class]

            patch_path = args.out / f"patch_{name}_{size}.pt"
            history_path = args.out / f"history_{name}_{size}.csv"

            print(
                f"\nTarget: {name}, size: {size}x{size}",
                flush=True
            )

            if patch_path.exists():

                optimized = torch.load(
                    patch_path,
                    map_location="cpu",
                    weights_only=True
                )

                print("Loaded existing patch.", flush=True)

            else:

                train_loader = create_target_loader(
                    train_dataset,
                    target_class,
                    args.batch_size,
                    args.seed
                )

                optimized, history = train_targeted_patch(
                    model,
                    train_loader,
                    size,
                    target_class,
                    args,
                    device,
                    sync
                )

                pd.DataFrame(history).to_csv(
                    history_path,
                    index=False
                )

                torch.save(optimized, patch_path)

            assert optimized.shape == (3, size, size)
            assert torch.isfinite(optimized).all()
            assert optimized.min() >= 0
            assert optimized.max() <= 1

            for placement in ("random", "fixed"):

                for kind in ("optimized", "noise", "real"):

                    key = (size, target_class, placement, kind)

                    if key in completed:
                        continue

                    if kind == "optimized":

                        patched, current_labels = evaluate(
                            optimized, placement
                        )

                        assert torch.equal(labels, current_labels)

                    else:

                        patched = baseline_predictions[
                            (placement, kind)
                        ]

                    metrics = targeted_score(
                        clean,
                        patched,
                        labels,
                        target_class
                    )

                    records.append({
                        "model": "resnet18",
                        "size": size,
                        "target_class": target_class,
                        "target_name": name,
                        "placement": placement,
                        "kind": kind,
                        **metrics
                    })

                    completed.add(key)

                    print(
                        f"{name} | {size}x{size} | "
                        f"{placement} | {kind} | "
                        f"ASR: {metrics['asr']:.2%}",
                        flush=True
                    )

            save_results(records, args)

    print("\nExperiments completed.")
    print("Results saved to:", args.out)


if __name__ == "__main__":
    main()
