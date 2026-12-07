"""Evaluate existing ResNet18 patches on CIFAR-10 classifiers; never train.

Reuses Member 1's predict(), score(), real_patches(), and pixel-space overlay.
Full 10,000-image evaluation only, batch 128, seed 661, no rotation/scaling.
"""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import platform
import time
from unittest.mock import patch as mock_patch

import torch
import torchvision
from torch.utils.data import SequentialSampler
from torchvision.transforms import ToTensor

import untargeted
from compatibility.vendor.PyTorch_CIFAR10.cifar10_models.densenet import densenet121
from compatibility.vendor.PyTorch_CIFAR10.cifar10_models.vgg import vgg16_bn
from dataset import CIFAR10_MEAN, CIFAR10_STD, create_dataloaders, normalize_for_classifier

ROOT = Path(__file__).resolve().parent
SIZES = (3, 5, 7, 16)
PLACEMENTS = ("random", "fixed")
KINDS = ("optimized", "noise", "real")
LABELS = {"vgg16_bn": "VGG16-BN", "densenet121": "DenseNet121", "resnet18": "ResNet18"}
WEIGHT_SHA = {
    "vgg16_bn": "9c10607463b05f9bf3b879eeb06f24e5ef80db2c25d7c3a0e642d6e4aa98cf5c",
    "densenet121": "8d5c7e8d0383f660de7201d1b29c9964c0f4393394e6066460bee04a68f01173",
    "resnet18": untargeted.SHA256,
}
FIELDS = ("Model", "Patch Size", "Placement", "Patch Type", "Clean Accuracy",
          "Patched Accuracy", "ASR Numerator", "ASR Denominator", "ASR (%)")


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def tensor_sha(value):
    value = value.detach().cpu().contiguous()
    digest = hashlib.sha256(f"{value.dtype}:{tuple(value.shape)}:".encode())
    digest.update(value.numpy().tobytes())
    return digest.hexdigest()


def state_sha(model):
    digest = hashlib.sha256()
    for key, value in model.state_dict().items():
        digest.update(key.encode())
        digest.update(tensor_sha(value).encode())
    return digest.hexdigest()


def relative(path):
    path = Path(path).resolve()
    return str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else path.name


def load_classifier(name, directory, device):
    path = directory / f"{name}.pt"
    require(path.is_file(), f"Missing existing weights: {relative(path)}; see docs/PRETRAINED_MODELS.md")
    digest = sha256_file(path)
    require(digest == WEIGHT_SHA[name], f"Unexpected {name} checkpoint SHA256")
    factory = {"vgg16_bn": vgg16_bn, "densenet121": densenet121,
               "resnet18": untargeted.resnet18}[name]
    model = factory(pretrained=False)
    state = torch.load(path, map_location="cpu", weights_only=True)
    loaded = model.load_state_dict(state, strict=True)
    require(not loaded.missing_keys and not loaded.unexpected_keys, "Strict load mismatch")
    model = model.to(device).eval().requires_grad_(False)
    def validate_logits(_model, inputs, output):
        require(tuple(inputs[0].shape[1:]) == (3, 32, 32), "Invalid classifier input shape")
        require(tuple(output.shape) == (len(inputs[0]), 10) and bool(torch.isfinite(output).all()),
                "Expected finite [B,10] classifier logits")
    model.register_forward_hook(validate_logits)
    return model, {"file": relative(path), "sha256": digest, "strict": True,
                   "missing_keys": list(loaded.missing_keys), "unexpected_keys": list(loaded.unexpected_keys)}


def build_patches(train_dataset, directory, seed, count):
    """Exactly Member 1's CPU noise and real-crop pools, including RNG order."""
    pools, metadata = {}, {}
    for size in SIZES:
        path = directory / f"patch_{size}.pt"
        learned = torch.load(path, map_location="cpu", weights_only=True)
        require(isinstance(learned, torch.Tensor), f"{path.name} is not a Tensor")
        require(tuple(learned.shape) == (3, size, size), f"Wrong shape: {path.name}")
        require(learned.dtype == torch.float32, f"Expected float32: {path.name}")
        require(bool(torch.isfinite(learned).all()) and learned.min() >= 0 and learned.max() <= 1,
                f"Invalid pixels: {path.name}")
        noise = torch.rand(count, 3, size, size,
                           generator=torch.Generator().manual_seed(seed + size))
        real = untargeted.real_patches(train_dataset, size, count, seed + size)
        # Record the indices and crop coordinates in the same order as real_patches.
        generator = torch.Generator().manual_seed(seed + size)
        indices = torch.randint(len(train_dataset), (count,), generator=generator).tolist()
        crops = []
        for pool_index, index in enumerate(indices):
            top, left = torch.randint(33 - size, (2,), generator=generator).tolist()
            expected = train_dataset[index][0][:, top:top + size, left:left + size]
            require(torch.equal(real[pool_index], expected), "Real-crop provenance mismatch")
            crops.append({"train_index": index, "top": top, "left": left})
        pools[size] = {"optimized": learned, "noise": noise, "real": real}
        metadata[str(size)] = {
            "optimized_file": relative(path), "optimized_file_sha256": sha256_file(path),
            "baseline_seed": seed + size, "baseline_pool": count, "real_crops": crops,
            "patches": {kind: {"shape": list(value.shape), "dtype": str(value.dtype),
                               "min": value.min().item(), "max": value.max().item(),
                               "tensor_sha256": tensor_sha(value)}
                        for kind, value in pools[size].items()},
        }
    return pools, metadata


def check_protocol(test, pools, seed):
    """Test real pixels through Member 1 predict using an input recorder.

    This is a preprocessing test, not an accuracy measurement. An independent
    slice oracle checks coverage, bottom-right, RNG, pool wraparound at 100,
    the short batch, and normalization for all 24 patch configurations.
    """
    iterator = iter(test)
    first = next(iterator)
    second = next(iterator)
    batches = [first, (second[0][:16], second[1][:16])]
    batch_sizes = [len(images) for images, _ in batches]
    require(batch_sizes == [128, 16], "Protocol test requires a 128 + 16 real-image batch")

    class Recorder(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.inputs = []

        def forward(self, images):
            self.inputs.append(images.clone())
            return images.new_zeros((len(images), 10))

    records = {}
    for size in SIZES:
        records[str(size)] = {}
        for placement in PLACEMENTS:
            generator = torch.Generator().manual_seed(seed)
            positions = [torch.randint(33 - size, (n, 2), generator=generator)
                         if placement == "random" else torch.full((n, 2), 32 - size)
                         for n in batch_sizes]
            records[str(size)][placement] = {
                "first_positions": positions[0][:8].tolist(), "legal_inclusive_range": [0, 32 - size],
            }
            for kind in KINDS:
                recorder, seen = Recorder(), 0
                untargeted.predict(recorder, batches, torch.device("cpu"), lambda: None,
                                   pools[size][kind], placement, seed)
                for (images, _), coordinates, actual in zip(batches, positions, recorder.inputs):
                    expected = images.clone()
                    value = pools[size][kind]
                    for index, (top, left) in enumerate(coordinates.tolist()):
                        current = value if value.ndim == 3 else value[(seen + index) % len(value)]
                        expected[index, :, top:top + size, left:left + size] = current
                    normalized = normalize_for_classifier(expected)
                    require(torch.equal(actual, normalized), f"Protocol mismatch {size}/{placement}/{kind}")
                    require(expected.shape == images.shape and expected.min() >= 0 and expected.max() <= 1,
                            "Overlay pixels or shape invalid")
                    seen += len(images)
    # Guard against accidentally replacing per-target denominators with source counts.
    labels = torch.tensor([0, 1, 2, 3])
    clean, changed = torch.tensor([0, 1, 9, 3]), torch.tensor([9, 1, 2, 9])
    value = untargeted.score(clean, changed, labels)
    require(value["n_originally_correct"] == 3 and abs(value["asr"] - 2 / 3) < 1e-7,
            "ASR clean-correct denominator check failed")
    return {"passed": True, "configurations": 24, "real_batch_sizes": batch_sizes,
            "pool_assignment": "global test index modulo 100", "positions": records,
            "checks": ["square slice oracle", "original-size coverage", "fixed bottom-right",
                       "seed-661 CPU randint per batch", "pool wraparound", "short batch",
                       "patch before normalization", "target-specific ASR denominator"]}


def evaluated_predict(model, test, device, value=None, placement="random", seed=661):
    start = time.perf_counter()
    predictions, labels = untargeted.predict(model, test, device, lambda: None,
                                            value, placement, seed, limit=None)
    require(len(labels) == len(predictions) == 10000, "Evaluation did not cover all 10,000 images")
    require(torch.equal(labels, torch.tensor(test.dataset.targets)), "Test order or labels changed")
    require(predictions.min() >= 0 and predictions.max() < 10, "Invalid predictions")
    require(not model.training and all(not p.requires_grad and p.grad is None for p in model.parameters()),
            "Classifier must remain eval, frozen, without parameter gradients")
    return predictions, labels, time.perf_counter() - start


def evaluate_conditions(name, model, clean, labels, test, device, pools, report, log):
    rows = []
    for size in SIZES:
        for placement in PLACEMENTS:
            for kind in KINDS:
                predictions, actual_labels, elapsed = evaluated_predict(
                    model, test, device, pools[size][kind], placement, report["settings"]["seed"])
                require(torch.equal(labels, actual_labels), "Clean/patched label alignment failed")
                metrics = untargeted.score(clean, predictions, labels)
                numerator = int(((clean == labels) & (predictions != labels)).sum())
                denominator = int((clean == labels).sum())
                require(denominator > 0 and metrics["n_originally_correct"] == denominator,
                        "Invalid target-specific denominator")
                require(abs(metrics["asr"] - numerator / denominator) < 1e-7, "ASR score mismatch")
                row = {"Model": LABELS[name], "Patch Size": size, "Placement": placement,
                       "Patch Type": kind, "Clean Accuracy": 100 * denominator / len(labels),
                       "Patched Accuracy": 100 * int((predictions == labels).sum()) / len(labels),
                       "ASR Numerator": numerator, "ASR Denominator": denominator,
                       "ASR (%)": 100 * numerator / denominator}
                rows.append(row)
                report["measurements"].append({**row, "seconds": elapsed, "member1_score": metrics,
                                               "prediction_sha256": tensor_sha(predictions)})
                log(f"{LABELS[name]} S={size} {placement} {kind}: ASR={row['ASR (%)']:.4f}% "
                    f"({numerator}/{denominator}), patched_acc={row['Patched Accuracy']:.2f}%, "
                    f"n=10000, {elapsed:.2f}s")
                save_report(report)
    return rows


def save_report(report):
    # The caller owns a new output directory; prior experiments are never overwritten.
    destination = Path(report["_output_directory"]) / "transfer_results.json"
    destination.write_text(json.dumps({k: v for k, v in report.items() if not k.startswith("_")}, indent=2) + "\n")


def plot_results(rows, source, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    colors = {"optimized": "#c43b35", "noise": "#387cb0", "real": "#338658"}
    names = {"optimized": "Optimized on ResNet18", "noise": "Random noise", "real": "Real-image crops"}
    fig, axes = plt.subplots(2, 2, figsize=(10, 7), sharex=True, sharey=True)
    for row, model in zip(axes, ("VGG16-BN", "DenseNet121")):
        for axis, placement in zip(row, PLACEMENTS):
            for kind in KINDS:
                values = [next(r["ASR (%)"] for r in rows if r["Model"] == model and
                               r["Patch Size"] == size and r["Placement"] == placement and r["Patch Type"] == kind)
                          for size in SIZES]
                axis.plot(SIZES, values, "o-", color=colors[kind], label=names[kind])
            axis.set(title=f"{model} | {placement}", xticks=SIZES, ylim=(0, 100), xlabel="Patch side length (pixels)")
            axis.grid(alpha=.25)
        row[0].set_ylabel("Untargeted ASR (%)")
    axes[0, 0].legend(fontsize=8)
    fig.suptitle("ResNet18 patches transferred without optimization\n10,000 CIFAR-10 test images; seed 661; no rotation/scaling")
    fig.tight_layout()
    fig.savefig(out / "transfer_asr_vs_size.png", dpi=180)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
    styles = {"ResNet18 (published source)": ("#555555", "s--"), "VGG16-BN": ("#7a49a5", "o-"),
              "DenseNet121": ("#db8437", "^-")}
    for axis, placement in zip(axes, PLACEMENTS):
        for model, (color, style) in styles.items():
            values = ([100 * source["results"][str(size)][placement]["optimized"]["asr"] for size in SIZES]
                      if model.startswith("ResNet18") else
                      [next(r["ASR (%)"] for r in rows if r["Model"] == model and r["Patch Size"] == size
                            and r["Placement"] == placement and r["Patch Type"] == "optimized") for size in SIZES])
            axis.plot(SIZES, values, style, color=color, label=model)
        axis.set(title=f"{placement} placement", xlabel="Patch side length (pixels)", xticks=SIZES, ylim=(0, 100))
        axis.grid(alpha=.25)
    axes[0].set_ylabel("Untargeted ASR (%)")
    axes[0].legend(fontsize=8)
    fig.suptitle("Same optimized patches: source versus transfer targets\nEach model uses its own clean-correct denominator")
    fig.tight_layout()
    fig.savefig(out / "transfer_comparison.png", dpi=180)
    plt.close(fig)


def run(args, log):
    start = time.perf_counter()
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    if device.type == "cuda":
        require(torch.cuda.is_available(), "CUDA requested but unavailable")
        torch.backends.cudnn.benchmark = False
    require(tuple(CIFAR10_MEAN) == (.4914, .4822, .4465) and
            tuple(CIFAR10_STD) == (.2471, .2435, .2616), "Unexpected dataset normalization")
    loaders = create_dataloaders(args.data, batch_size=128, num_workers=0, download=False, pin_memory=False)
    test, train = loaders.test_evaluation, loaders.patch_optimization.dataset
    require(len(test.dataset) == 10000 and len(train) == 50000, "Unexpected dataset sizes")
    require(isinstance(test.sampler, SequentialSampler) and test.batch_size == 128 and not test.drop_last,
            "Test loader must be sequential, batch 128, keep final 16")
    require(isinstance(test.dataset.transform, ToTensor) and isinstance(train.transform, ToTensor),
            "Expected unaugmented, unnormalized ToTensor datasets")
    source_path = args.patches / "results.json"
    source = json.loads(source_path.read_text())
    require(source["settings"]["batch_size"] == 128 and source["settings"]["seed"] == args.seed and
            source["settings"]["baseline_pool"] == 100 and source["settings"]["eval_limit"] is None,
            "Source experiment settings differ; review rather than silently change protocol")
    pools, patch_metadata = build_patches(train, args.patches, args.seed, 100)
    tracked_inputs = [ROOT / n for n in ("dataset.py", "patch.py", "eot.py", "untargeted.py",
                      "docs/UNTARGETED.md", "docs/PRETRAINED_MODELS.md")]
    tracked_inputs += [ROOT / "compatibility/vendor/PyTorch_CIFAR10/cifar10_models" / f"{name}.py"
                       for name in ("vgg", "densenet", "resnet")]
    tracked_inputs += [source_path, args.patches / "asr_summary.csv"]
    tracked_inputs += [args.patches / f"patch_{size}.pt" for size in SIZES]
    inputs_before = {relative(p): sha256_file(p) for p in tracked_inputs}
    report = {
        "status": "RUNNING", "started_utc": datetime.now(timezone.utc).isoformat(),
        "_output_directory": str(args.out),
        "environment": {"python": platform.python_version(), "torch": torch.__version__,
                        "torchvision": torchvision.__version__, "platform": platform.platform(),
                        "device": str(device), "threads": torch.get_num_threads(),
                        "cuda_available": torch.cuda.is_available(),
                        "device_name": torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU"},
        "settings": {"batch_size": 128, "test_count": 10000, "train_count": 50000, "shuffle": False,
                     "seed": args.seed, "patch_sizes": list(SIZES), "placements": list(PLACEMENTS),
                     "patch_types": list(KINDS), "shape": "square", "rotation": False, "scaling": False,
                     "fixed_position": "bottom-right (32-S,32-S)",
                     "random_position": "CPU torch.randint(33-S,(B,2)); fresh seed-661 stream per evaluation",
                     "mean": list(CIFAR10_MEAN), "std": list(CIFAR10_STD),
                     "baseline_pool": 100, "baseline_seed": "661 + patch side length", "verify_source": args.verify_source},
        "provenance": {"base_preprocessing_commit": "28d071ab4e7e1129b47d46d0e1bd07c33527490c",
                       "transfer_code_sha256": sha256_file(Path(__file__)),
                       "input_files_before": inputs_before,
                       "test_image_array_sha256": hashlib.sha256(test.dataset.data.tobytes()).hexdigest(),
                       "train_image_array_sha256": hashlib.sha256(train.data.tobytes()).hexdigest(),
                       "test_labels_sha256": tensor_sha(torch.tensor(test.dataset.targets)),
                       "source_results_sha256": sha256_file(source_path)},
        "patches": patch_metadata, "models": {}, "measurements": [],
        "source_published": {"origin": relative(source_path), "device": "Colab GPU (source docs)",
                             "results": source["results"]},
        "limitations": ["One seed and one trained patch per size; no confidence intervals.",
                        "Source baseline pools and placement arrays were not saved; their original tensor hashes are unavailable.",
                        "Baselines are regenerated with Member 1's exact CPU generation functions and RNG order; hashes and real-crop provenance are recorded here.",
                        "Published source results were produced on Colab GPU; this run records its actual device. Small cross-environment numerical differences are possible.",
                        "Square patches only. Circular and equal-area shape ablations are outside this evaluation."],
    }
    log(f"Environment: Python {platform.python_version()}, torch {torch.__version__}, "
        f"torchvision {torchvision.__version__}, device={device}, threads={args.threads}")
    # Fail immediately if any evaluation path unexpectedly invokes the EOT API.
    with mock_patch.object(untargeted, "apply_eot", side_effect=RuntimeError("EOT is forbidden in transfer evaluation")):
        report["protocol_validation"] = check_protocol(test, pools, args.seed)
        log("Protocol preflight PASSED: 24 real-pixel slice-oracle checks; no rotation/scaling; target ASR denominator.")
        models, cleans = {}, {}
        names = ["vgg16_bn", "densenet121"] + (["resnet18"] if args.verify_source else [])
        for name in names:
            model, weights = load_classifier(name, args.weights, device)
            before = state_sha(model)
            clean, labels, elapsed = evaluated_predict(model, test, device, seed=args.seed)
            count = int((clean == labels).sum())
            require(count > 0, "No clean-correct images")
            models[name], cleans[name] = model, (clean, labels)
            report["models"][name] = {"weights": weights, "state_sha256_before": before,
                                      "clean_correct": count, "clean_accuracy_percent": count / 100,
                                      "clean_seconds": elapsed, "clean_prediction_sha256": tensor_sha(clean),
                                      "eval_mode": True, "all_parameters_frozen": True}
            log(f"Clean {LABELS[name]}: {count}/10000 = {count/100:.2f}%; strict=True; frozen/eval; {elapsed:.2f}s")
            save_report(report)
        rows = []
        # Optional source rerun tests whether baseline regeneration reproduces the published source metrics.
        order = (["resnet18"] if args.verify_source else []) + ["vgg16_bn", "densenet121"]
        for name in order:
            measured = evaluate_conditions(name, models[name], *cleans[name], test, device, pools, report, log)
            if name != "resnet18":
                rows.extend(measured)
            else:
                comparisons = []
                for row in measured:
                    old = source["results"][str(row["Patch Size"])][row["Placement"]][row["Patch Type"]]
                    comparisons.append({"size": row["Patch Size"], "placement": row["Placement"],
                                        "patch_type": row["Patch Type"], "published_asr_percent": 100 * old["asr"],
                                        "rerun_asr_percent": row["ASR (%)"],
                                        "delta_percentage_points": row["ASR (%)"] - 100 * old["asr"],
                                        "same_clean_denominator": row["ASR Denominator"] == old["n_originally_correct"],
                                        "same_rounded_numerator": row["ASR Numerator"] == round(old["asr"] * old["n_originally_correct"]),
                                        "same_rounded_patched_correct": round(row["Patched Accuracy"] * 100) == round(old["patched_acc"] * 10000)})
                report["source_reproduction"] = {"comparisons": comparisons,
                    "all_counts_match": all(c["same_clean_denominator"] and c["same_rounded_numerator"] and
                                            c["same_rounded_patched_correct"] for c in comparisons)}
                log(f"Source reproduction: all 24 ASR/patched counts match = {report['source_reproduction']['all_counts_match']}")
            after = state_sha(models[name])
            require(after == report["models"][name]["state_sha256_before"], f"{name} model state changed")
            report["models"][name]["state_sha256_after"] = after
            report["models"][name]["parameters_and_buffers_unchanged"] = True
        require(len(rows) == 48, "Expected exactly 48 target evaluation conditions")
    for size in SIZES:
        for kind in KINDS:
            require(tensor_sha(pools[size][kind]) == patch_metadata[str(size)]["patches"][kind]["tensor_sha256"],
                    "Patch or baseline pixels changed")
    inputs_after = {relative(p): sha256_file(p) for p in tracked_inputs}
    require(inputs_after == inputs_before, "Existing project inputs changed")
    require(hashlib.sha256(test.dataset.data.tobytes()).hexdigest() ==
            report["provenance"]["test_image_array_sha256"] and
            hashlib.sha256(train.data.tobytes()).hexdigest() ==
            report["provenance"]["train_image_array_sha256"], "Dataset image arrays changed")
    for name in names:
        require(sha256_file(args.weights / f"{name}.pt") == WEIGHT_SHA[name], "Weight file changed")
    report["provenance"]["input_files_after"] = inputs_after
    report["validation"] = {"patches_unchanged": True, "models_unchanged": True,
                             "existing_input_files_unchanged": True, "weight_files_unchanged": True,
                             "eot_disabled": True, "full_test_set_each_condition": True}
    with (args.out / "transfer_asr.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    plot_results(rows, source, args.out)
    report["status"] = "PASSED"
    report["total_seconds"] = time.perf_counter() - start
    report["completed_utc"] = datetime.now(timezone.utc).isoformat()
    save_report(report)
    log(f"PASSED: {len(rows)} target configurations x 10000 images; no training; "
        f"all patches/weights/model parameters and buffers unchanged; {report['total_seconds']:.2f}s")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "data")
    parser.add_argument("--patches", type=Path, default=ROOT / "outputs/untargeted")
    parser.add_argument("--weights", type=Path, default=ROOT / "compatibility/vendor/PyTorch_CIFAR10/cifar10_models/state_dicts")
    parser.add_argument("--out", type=Path, default=ROOT / "outputs/transferability")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--seed", type=int, choices=(661,), default=661)
    parser.add_argument("--verify-source", action="store_true", help="also rerun all 24 ResNet18 source conditions; never retrain")
    args = parser.parse_args()
    if args.threads < 1:
        parser.error("--threads must be positive")
    if args.out.exists() and any(args.out.iterdir()):
        parser.error("Output directory is not empty; choose a new --out to preserve existing evidence")
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / "test.log").open("x", buffering=1) as stream:
        def log(message):
            print(message, flush=True)
            stream.write(message + "\n")
        try:
            log("Command: python transfer.py --device " + args.device + " --threads " + str(args.threads) +
                " --seed 661" + (" --verify-source" if args.verify_source else ""))
            run(args, log)
        except Exception:
            import traceback
            stream.write(traceback.format_exc())
            raise


if __name__ == "__main__":
    main()
