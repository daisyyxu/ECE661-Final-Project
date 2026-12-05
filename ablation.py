"""Controlled placement/shape training ablations; no rotation or scaling.

Reuses dataset.py and Member 1's strict ResNet18 loader, predict(), score(),
negative cross-entropy/Adam/clamp training recipe. Explicit stored replay plans
control sample order, initialization, and per-image placement independently.
"""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import platform
import time
from unittest.mock import patch as mock_patch

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import torch
import torch.nn.functional as F
import torchvision
from torch.utils.data import DataLoader, SequentialSampler

import untargeted
from dataset import CIFAR10_MEAN, CIFAR10_STD, create_dataloaders, normalize_for_classifier
from patch import PATCH_SIZES, make_patch_mask

ROOT = Path(__file__).resolve().parent
CASES = [("square", 7, "random"), ("square", 7, "fixed"),
         ("square", 16, "random"), ("square", 16, "fixed"),
         ("circular", 7, "random"), ("circular", 16, "random"),
         ("circular", 9, "random"), ("circular", 19, "random")]
FIELDS = ["Configuration", "Model", "Patch Shape", "Patch Size", "Effective Patch Area",
          "Training Placement", "Evaluation Placement", "Random Seed", "Training Steps",
          "Optimizer", "Learning Rate", "Clean Accuracy", "Patched Accuracy",
          "ASR Numerator", "ASR Denominator", "ASR (%)"]
SHAPE_FIELDS = ["Comparison", "Reference Square Size", "Reference Square Area",
                "Area Error Pixels", "Area Error (%)"] + FIELDS


def require(value, message):
    if not value:
        raise RuntimeError(message)


def file_sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for data in iter(lambda: stream.read(1024*1024), b""):
            h.update(data)
    return h.hexdigest()


def tensor_sha(value):
    value = value.detach().cpu().contiguous()
    h = hashlib.sha256(f"{value.dtype}:{tuple(value.shape)}:".encode())
    h.update(value.numpy().tobytes())
    return h.hexdigest()


def state_sha(model):
    h = hashlib.sha256()
    for name, value in model.state_dict().items():
        h.update(name.encode())
        h.update(tensor_sha(value).encode())
    return h.hexdigest()


def configure(device, threads=4):
    torch.set_num_threads(threads)
    torch.manual_seed(661)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    device = torch.device(device)
    if device.type == "cuda":
        require(torch.cuda.is_available(), "CUDA requested but unavailable")
        if device.index is None:
            device = torch.device("cuda", 0)
        torch.cuda.set_per_process_memory_fraction(0.20, device)
    return device


def environment(device):
    return {"python": platform.python_version(), "torch": torch.__version__,
            "torchvision": torchvision.__version__, "platform": platform.platform(),
            "device": str(device), "cuda_build": torch.version.cuda,
            "device_name": torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU",
            "threads": torch.get_num_threads(), "deterministic_algorithms": True,
            "tf32": False, "mixed_precision": False}


def patch_mask(size, shape, device=None):
    """Spatial bool [1,S,S] mask. Extended sizes affect this experiment only.

    The existing pixel-center circle rule is extended to sizes 9 and 19 for
    area matching, without changing patch.py's public supported sizes.
    Effective area is the spatial bool sum, not a three-channel count.
    """
    if isinstance(size, bool) or not isinstance(size, int) or not 1 <= size <= 32:
        raise ValueError("size must be an integer in [1,32]")
    if shape not in ("square", "circular"):
        raise ValueError("shape must be square or circular")
    if size in PATCH_SIZES:
        return make_patch_mask(size, shape, device=device)
    if shape == "square":
        return torch.ones((1, size, size), dtype=torch.bool, device=device)
    x = torch.arange(size, dtype=torch.float64, device=device)
    center = (size-1)/2
    return (((x[:, None]-center)**2+(x[None, :]-center)**2) <= center**2).unsqueeze(0)


def overlay_at(images, patch, positions, shape="square"):
    """Differentiable hard overwrite at explicit CPU/GPU [B,2] positions.

    No resampling, alpha interpolation, rotation, scaling, or RNG calls.
    Existing masks are reused; a vectorized gather supports replay and the
    ablation-only 9/19 sizes. Tests compare it with patch.overlay_patch.
    """
    size = patch.shape[-1]
    if images.ndim != 4 or tuple(images.shape[1:]) != (3, 32, 32):
        raise ValueError("images must be [B,3,32,32]")
    if tuple(patch.shape) != (3, size, size) or not images.is_floating_point():
        raise ValueError("patch must be [3,S,S] and images floating point")
    if patch.dtype != images.dtype or patch.device != images.device:
        raise ValueError("image/patch dtype and device must match")
    if positions.shape != (len(images), 2) or positions.dtype != torch.int64:
        raise ValueError("positions must be int64 [B,2]")
    if not bool(((positions >= 0) & (positions <= 32-size)).all()):
        raise ValueError("Patch bounding box must fit inside the image")
    positions = positions.to(images.device)
    axis = torch.arange(32, device=images.device)
    y = axis[None, :, None]-positions[:, 0, None, None]
    x = axis[None, None, :]-positions[:, 1, None, None]
    inside = (y >= 0) & (y < size) & (x >= 0) & (x < size)
    yy, xx = y.clamp(0, size-1), x.clamp(0, size-1)
    active = inside & patch_mask(size, shape, images.device)[0, yy, xx]
    canvas = patch[:, yy, xx].permute(1, 0, 2, 3)
    return torch.where(active[:, None], canvas, images)


def build_replay(steps=3000, seed=661, train_count=50000, batch_size=128):
    """Save actual randomness, rather than relying on branch-dependent seeds.

    Index DataLoader matches Member 1's seeded shuffle/drop_last order.
    Independent role-specific generators use the same documented base seed.
    Shared uniforms map to each size's whole legal placement range.
    """
    if steps < 1 or train_count < batch_size:
        raise ValueError("positive steps and at least one full batch are required")
    loader = DataLoader(torch.arange(train_count), batch_size=batch_size, shuffle=True,
                        drop_last=True, generator=torch.Generator().manual_seed(seed))
    batches = []
    while len(batches) < steps:
        for indices in loader:
            batches.append(indices.to(torch.int32))
            if len(batches) == steps:
                break
    return {"train_indices": torch.stack(batches),
            "train_uniforms": torch.rand((steps, batch_size, 2), dtype=torch.float64,
                                          generator=torch.Generator().manual_seed(seed)),
            "test_uniforms": torch.rand((10000, 2), dtype=torch.float64,
                                         generator=torch.Generator().manual_seed(seed)),
            "initial_canvas": torch.rand((3, 32, 32), generator=torch.Generator().manual_seed(seed))}


def positions_from_uniform(uniforms, size, placement="random"):
    if placement not in ("random", "fixed"):
        raise ValueError("placement must be random or fixed")
    if uniforms.shape[-1] != 2 or not 1 <= size <= 32:
        raise ValueError("Invalid uniforms shape or patch size")
    if placement == "fixed":
        return torch.full(uniforms.shape, 32-size, dtype=torch.int64, device=uniforms.device)
    if not bool(torch.isfinite(uniforms).all()) or not bool(((uniforms >= 0) & (uniforms < 1)).all()):
        raise ValueError("uniforms must be finite in [0,1)")
    return (uniforms*(33-size)).floor().to(torch.int64)


def initial_patch(replay, size):
    origin = (32-size)//2
    return replay["initial_canvas"][:, origin:origin+size, origin:origin+size].clone()


def load_data(data, device):
    require(tuple(CIFAR10_MEAN) == (.4914, .4822, .4465) and
            tuple(CIFAR10_STD) == (.2471, .2435, .2616), "Normalization differs")
    loaders = create_dataloaders(data, batch_size=128, download=False, num_workers=0, pin_memory=False)
    require(len(loaders.patch_optimization.dataset) == 50000 and len(loaders.test_evaluation.dataset) == 10000,
            "Expected CIFAR-10 50,000/10,000 splits")
    require(isinstance(loaders.test_evaluation.sampler, SequentialSampler) and not loaders.test_evaluation.drop_last,
            "Test data must be ordered and complete")
    require(isinstance(loaders.patch_optimization.dataset.transform, torchvision.transforms.ToTensor) and
            isinstance(loaders.test_evaluation.dataset.transform, torchvision.transforms.ToTensor),
            "Raw ToTensor-only data required")
    # Materialize the existing transform outputs once; no alternative pixel
    # conversion or preprocessing implementation is introduced.
    train_loader = DataLoader(loaders.patch_optimization.dataset, batch_size=1024, shuffle=False)
    train_batches = list(train_loader)
    train_images = torch.cat([x for x, _ in train_batches]).to(device)
    train_labels = torch.cat([y for _, y in train_batches]).to(device)
    test_batches = list(loaders.test_evaluation)
    test_images = torch.cat([x for x, _ in test_batches]).to(device)
    test_labels = torch.cat([y for _, y in test_batches])
    require(train_images.min() >= 0 and train_images.max() <= 1 and
            test_images.min() >= 0 and test_images.max() <= 1, "Pixel range must be [0,1]")
    require(torch.equal(test_labels, torch.tensor(loaders.test_evaluation.dataset.targets)), "Test order differs")
    return (train_images, train_labels), (test_images, test_labels)


class EvaluationLoader:
    def __init__(self, data, patch=None, positions=None, shape="square"):
        self.images, self.labels = data
        self.patch, self.positions, self.shape = patch, positions, shape

    def __iter__(self):
        for start in range(0, len(self.labels), 128):
            images = self.images[start:start+128]
            if self.patch is not None:
                images = overlay_at(images, self.patch, self.positions[start:start+128], self.shape)
            yield images, self.labels[start:start+128]


def predictions(model, data, device, patch=None, positions=None, shape="square"):
    # predict() remains the single normalization/classification implementation.
    loader = EvaluationLoader(data, patch, positions, shape)
    result, labels = untargeted.predict(model, loader, device, lambda: None, patch=None, limit=None)
    require(len(result) == len(labels) == 10000 and torch.equal(labels, data[1]), "Full ordered test set required")
    require(not model.training and all(not p.requires_grad and p.grad is None for p in model.parameters()),
            "Model must remain frozen/eval")
    return result, labels


def optimize(model, train_data, replay, size, shape, placement, *, steps=3000, lr=.05, device="cpu", log=print):
    """Member 1's -CE / Adam / pixel clamp recipe, with replayable geometry."""
    device = torch.device(device)
    images, labels = train_data
    initial = initial_patch(replay, size).to(device)
    patch = initial.clone().requires_grad_(True)
    mask = patch_mask(size, shape, device).expand_as(patch)
    positions = positions_from_uniform(replay["train_uniforms"][:steps], size, placement).to(device)
    indices = replay["train_indices"][:steps].to(device=device, dtype=torch.int64)
    optimizer = torch.optim.Adam([patch], lr=lr, betas=(.9, .999), eps=1e-8,
                                 weight_decay=0, amsgrad=False, foreach=False)
    curve, start = [], time.perf_counter()
    for step in range(steps):
        batch, target = images[indices[step]], labels[indices[step]]
        patched = overlay_at(batch, patch, positions[step], shape)
        logits = model(normalize_for_classifier(patched))
        loss = -F.cross_entropy(logits, target)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        require(patch.grad is not None and bool(torch.isfinite(patch.grad).all()) and
                bool((patch.grad[mask] != 0).any()), "Patch gradients must be finite and nonzero")
        require(not bool((patch.grad[~mask] != 0).any()), "Masked-out pixels received gradients")
        optimizer.step()
        with torch.no_grad():
            patch.clamp_(0, 1)
        if step == 0 or (step+1) % 100 == 0 or step+1 == steps:
            item = {"step": step+1, "cross_entropy": -loss.item(), "seconds": time.perf_counter()-start}
            curve.append(item)
            log(f"TRAIN {shape}_{size}_{placement} step={step+1}/{steps} CE={item['cross_entropy']:.6f} "
                f"elapsed={item['seconds']:.2f}s")
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    require(bool(torch.equal(patch.detach()[~mask], initial[~mask])), "Inactive patch pixels changed")
    require(bool(torch.isfinite(patch).all()) and patch.min() >= 0 and patch.max() <= 1, "Invalid trained patch")
    return patch.detach().cpu(), {"seconds": time.perf_counter()-start, "curve": curve,
            "initial_tensor_sha256": tensor_sha(initial), "train_positions_sha256": tensor_sha(positions),
            "train_indices_sha256": tensor_sha(indices), "inactive_pixels_unchanged": True,
            "all_step_gradients_finite_nonzero": True}


def gradient_probe(model, images, labels, replay, device):
    patch = initial_patch(replay, 7).to(device).requires_grad_(True)
    positions = positions_from_uniform(replay["train_uniforms"][0], 7).to(device)
    logits = model(normalize_for_classifier(overlay_at(images, patch, positions, "square")))
    loss = F.cross_entropy(logits, labels)
    loss.backward()
    require(patch.grad is not None and bool(torch.isfinite(patch.grad).all()) and bool((patch.grad != 0).any()),
            "Gradient probe failed")
    return {"logits": logits.detach().cpu(), "loss": loss.detach().cpu(), "gradient": patch.grad.detach().cpu()}


def prepare_cpu_reference(args, log):
    device = configure("cpu", args.threads)
    require(not args.out.exists(), "Refusing to overwrite existing ablation output")
    args.out.mkdir(parents=True)
    replay = build_replay(args.steps)
    torch.save(replay, args.out/"replay_plan.pt")
    log("CPU reference: caching existing raw ToTensor data; no downloads")
    train, test = load_data(args.data, device)
    model = untargeted.load_resnet18(args.weights, device)
    before = state_sha(model)
    clean, labels = predictions(model, test, device)
    batch_indices = replay["train_indices"][0].long()
    probe = gradient_probe(model, train[0][batch_indices], train[1][batch_indices], replay, device)
    require(before == state_sha(model), "CPU reference model state changed")
    reference = {"clean_predictions": clean, **probe}
    torch.save(reference, args.out/"cpu_reference.pt")
    metadata = {"environment": environment(device), "clean_correct": int((clean == labels).sum()),
                "clean_accuracy_percent": 100*int((clean == labels).sum())/10000,
                "weights_sha256": file_sha(args.weights), "model_state_sha256": before,
                "clean_predictions_sha256": tensor_sha(clean),
                "replay_sha256": file_sha(args.out/"replay_plan.pt"),
                "replay_tensors": {k: {"shape": list(v.shape), "dtype": str(v.dtype), "sha256": tensor_sha(v)} for k,v in replay.items()},
                "training_image_sha256": tensor_sha(train[0]), "test_image_sha256": tensor_sha(test[0]),
                "script_sha256": file_sha(Path(__file__))}
    (args.out/"cpu_reference.json").write_text(json.dumps(metadata, indent=2)+"\n")
    log(f"CPU_REFERENCE_PASSED clean={metadata['clean_correct']}/10000={metadata['clean_accuracy_percent']:.2f}%; finite nonzero patch gradient")


def write_csv(path, rows, fields):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def save_report(out, report):
    (out/"ablation_results.json").write_text(json.dumps(report, indent=2)+"\n")


def evaluate_patch(model, test, clean, replay, value, case, placement, args, log):
    shape, size, training = case
    device = next(model.parameters()).device
    positions = positions_from_uniform(replay["test_uniforms"], size, placement)
    patch = value.to(device)
    before = tensor_sha(patch)
    start = time.perf_counter()
    first, labels = predictions(model, test, device, patch, positions, shape)
    second, repeated_labels = predictions(model, test, device, patch, positions, shape)
    require(torch.equal(first, second) and torch.equal(labels, repeated_labels), "Full-test replay is not reproducible")
    require(before == tensor_sha(patch), "Evaluation mutated patch")
    score = untargeted.score(clean, first, labels)
    numerator = int(((clean == labels) & (first != labels)).sum())
    denominator = int((clean == labels).sum())
    require(denominator > 0 and score["n_originally_correct"] == denominator and
            abs(score["asr"]-numerator/denominator) < 1e-7, "ASR denominator mismatch")
    name = f"{shape}_{size}_{training}"
    row = {"Configuration": name, "Model": "ResNet18", "Patch Shape": shape, "Patch Size": size,
           "Effective Patch Area": int(patch_mask(size, shape).sum()),
           "Training Placement": training, "Evaluation Placement": placement,
           "Random Seed": 661, "Training Steps": args.steps, "Optimizer": "Adam", "Learning Rate": args.lr,
           "Clean Accuracy": denominator/100, "Patched Accuracy": int((first == labels).sum())/100,
           "ASR Numerator": numerator, "ASR Denominator": denominator, "ASR (%)": 100*numerator/denominator}
    evidence = {**row, "prediction_sha256": tensor_sha(first), "test_positions_sha256": tensor_sha(positions),
                "replay_identical": True, "test_images_per_pass": 10000, "passes": 2,
                "seconds": time.perf_counter()-start, "member1_score": score}
    log(f"EVAL {name} test={placement} area={row['Effective Patch Area']} ASR={row['ASR (%)']:.4f}% "
        f"({numerator}/{denominator}) patched_acc={row['Patched Accuracy']:.2f}%; two full passes identical")
    return row, evidence


def make_shape_rows(rows):
    result = []
    for comparison, pairs in (("same_bounding_box", ((7,7),(16,16))), ("area_matched", ((7,9),(16,19)))):
        for square_size, circle_size in pairs:
            reference = square_size**2
            for shape, size in (("square",square_size),("circular",circle_size)):
                row = next(r for r in rows if r["Configuration"] == f"{shape}_{size}_random" and r["Evaluation Placement"] == "random")
                delta = row["Effective Patch Area"]-reference
                result.append({"Comparison":comparison,"Reference Square Size":square_size,"Reference Square Area":reference,
                               "Area Error Pixels":delta,"Area Error (%)":100*delta/reference,**row})
    return result


def plot_placement(rows, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1,2,figsize=(10,4),sharey=True)
    for ax,size in zip(axes,(7,16)):
        for offset,training,color in ((-.18,"random","#377eb8"),(.18,"fixed","#e1812c")):
            vals=[next(r["ASR (%)"] for r in rows if r["Patch Size"]==size and r["Training Placement"]==training and r["Evaluation Placement"]==place) for place in ("random","fixed")]
            bars=ax.bar([offset,1+offset],vals,width=.36,color=color,label=f"{training.capitalize()} training")
            ax.bar_label(bars,fmt="%.2f",padding=3,fontsize=9)
        ax.set(title=f"Square {size}x{size}",xticks=[0,1],xticklabels=["Random","Bottom-right fixed"],
               xlabel="Evaluation placement",ylim=(0,105))
        ax.grid(axis="y",alpha=.25)
    axes[0].set_ylabel("Untargeted ASR (%)")
    axes[0].legend(fontsize=9)
    fig.suptitle("Placement training ablation | ResNet18 | no rotation/scaling")
    fig.tight_layout()
    fig.savefig(out/"placement_comparison.png",dpi=180)
    plt.close(fig)


def plot_shape(rows, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,2,figsize=(11,4.5),sharey=True)
    for ax,comparison,title in zip(axes,("same_bounding_box","area_matched"),
            ("Same bounding box: unequal areas","Equal / near-equal area: different boxes")):
        selected=[r for r in rows if r["Comparison"]==comparison]
        for offset,shape,color in ((-.18,"square","#377eb8"),(.18,"circular","#55a868")):
            vals=[next(r["ASR (%)"] for r in selected if r["Patch Shape"]==shape and r["Reference Square Size"]==size) for size in (7,16)]
            bars=ax.bar([offset,1+offset],vals,width=.36,color=color,label=shape.capitalize())
            ax.bar_label(bars,fmt="%.2f",padding=3,fontsize=9)
        labels=[]
        for size in (7,16):
            sq=next(r for r in selected if r["Patch Shape"]=="square" and r["Reference Square Size"]==size)
            ci=next(r for r in selected if r["Patch Shape"]=="circular" and r["Reference Square Size"]==size)
            labels.append(f"S={sq['Patch Size']} vs {ci['Patch Size']}\nArea {sq['Effective Patch Area']} vs {ci['Effective Patch Area']}")
        ax.set(title=title,xticks=[0,1],xticklabels=labels,ylim=(0,105))
        ax.grid(axis="y",alpha=.25)
    axes[0].set_ylabel("Untargeted ASR (%)")
    axes[0].legend(fontsize=9)
    fig.suptitle("Shape ablation | random training and evaluation | ResNet18")
    fig.text(.5,.01,"Area-matched: 49 vs 49 pixels (exact); 256 vs 253 pixels (-1.17%, approximate)",ha="center",fontsize=9)
    fig.tight_layout(rect=(0,.04,1,1))
    fig.savefig(out/"shape_comparison.png",dpi=180)
    plt.close(fig)


def plot_patches(patches, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(2,4,figsize=(12,6))
    for ax,case in zip(axes.flat,CASES):
        shape,size,placement=case
        name=f"{shape}_{size}_{placement}"
        rgb=patches[name].permute(1,2,0).numpy()
        mask=patch_mask(size,shape)[0].numpy()
        ax.imshow(rgb)
        ax.imshow(~mask,cmap="gray",vmin=0,vmax=1,alpha=(~mask).astype(float))
        ax.set_title(f"{shape} {size}x{size} | {placement}\nArea {int(mask.sum())}",fontsize=10)
        ax.axis("off")
    fig.suptitle("Independently optimized patches (white = outside the mask)")
    fig.tight_layout()
    fig.savefig(out/"patches.png",dpi=180)
    plt.close(fig)


def run_experiments(args, log):
    device=configure(args.device,args.threads)
    require((args.out/"cpu_reference.json").is_file(), "Run --prepare-cpu first")
    require(not (args.out/"ablation_results.json").exists(), "Existing experiment results must not be overwritten")
    metadata=json.loads((args.out/"cpu_reference.json").read_text())
    require(metadata["script_sha256"]==file_sha(Path(__file__)), "CPU reference used different ablation code")
    replay=torch.load(args.out/"replay_plan.pt",map_location="cpu",weights_only=True)
    reference=torch.load(args.out/"cpu_reference.pt",map_location="cpu",weights_only=True)
    require(replay["train_indices"].shape==(args.steps,128), "Replay steps/batch mismatch")
    require(file_sha(args.out/"replay_plan.pt")==metadata["replay_sha256"], "Replay file changed")
    train,test=load_data(args.data,device)
    require(tensor_sha(train[0])==metadata["training_image_sha256"] and tensor_sha(test[0])==metadata["test_image_sha256"],
            "Environment change altered pixel preprocessing")
    model=untargeted.load_resnet18(args.weights,device)
    model_before=state_sha(model)
    clean,labels=predictions(model,test,device)
    require(torch.equal(clean,reference["clean_predictions"]), "CPU/experiment clean predictions differ")
    idx=replay["train_indices"][0].to(device=device,dtype=torch.int64)
    probe=gradient_probe(model,train[0][idx],train[1][idx],replay,device)
    grad_relative=(probe["gradient"]-reference["gradient"]).norm().item()/reference["gradient"].norm().item()
    logit_max=(probe["logits"]-reference["logits"]).abs().max().item()
    loss_difference=abs(probe["loss"].item()-reference["loss"].item())
    require(grad_relative < .001 and logit_max < .001 and loss_difference < .0001, "CPU/experiment numerical consistency failed")
    # A short independent repeat checks optimizer/replay determinism before 3,000-step runs.
    first,_=optimize(model,train,replay,7,"circular","random",steps=3,device=device,log=lambda _:None)
    second,_=optimize(model,train,replay,7,"circular","random",steps=3,device=device,log=lambda _:None)
    require(torch.equal(first,second), "Short training replay is not bitwise reproducible")
    require(state_sha(model)==model_before, "Preflight altered model state")
    log(f"ENVIRONMENT_CHECK_PASSED clean={int((clean==labels).sum())}/10000; "
        f"max_logit_diff={logit_max:.3g}; CE_diff={loss_difference:.3g}; grad_relative_L2={grad_relative:.3g}; short_training_replay=identical")
    report={"status":"RUNNING","started_utc":datetime.now(timezone.utc).isoformat(),
            "base_preprocessing_commit":"28d071ab4e7e1129b47d46d0e1bd07c33527490c",
            "environment":environment(device),"cpu_reference":metadata,
            "environment_consistency":{"all_10000_clean_predictions_identical":True,
                "max_logit_abs_difference":logit_max,"cross_entropy_abs_difference":loss_difference,
                "patch_gradient_relative_L2_error":grad_relative,"short_training_replay_identical":True},
            "settings":{"model":"ResNet18","seed":661,"steps":args.steps,"batch_size":128,
                "optimizer":"Adam","learning_rate":args.lr,"betas":[.9,.999],"eps":1e-8,"weight_decay":0,
                "amsgrad":False,"foreach":False,"loss":"minimize negative true-label cross entropy",
                "rotation":False,"scaling":False,"mean":list(CIFAR10_MEAN),"std":list(CIFAR10_STD),
                "initialization":"center crop of stored uniform [3,32,32] canvas, seed 661",
                "training_order":"stored seeded DataLoader indices; shuffle=True, drop_last=True",
                "placement":"stored float64 uniform pairs, floor(u*(33-S)); fixed=(32-S,32-S)",
                "evaluation":"10000 ordered test images, batch128, same replay stream, two complete passes each"},
            "source_files_sha256":{n:file_sha(ROOT/n) for n in ("dataset.py","patch.py","eot.py","untargeted.py","ablation.py","test_ablation.py")},
            "weights_sha256":file_sha(args.weights),"model_state_sha256_before":model_before,
            "replay_file_sha256":file_sha(args.out/"replay_plan.pt"),"training":{},"evaluations":[],
            "limitations":["One seed and one independently optimized tensor per configuration; no confidence intervals.",
                "Historical patches trained with rotation/scaling cannot be reused as matched no-transform controls.",
                "Replay-uniform placement is uniform over all legal positions but does not reproduce legacy torch.randint seed locations.",
                "Same-box shapes have unequal actual areas. Area-matched shapes have different bounding boxes and legal-position ranges.",
                "Cross-size positions use the same stored uniform quantiles; exact top-left coordinates necessarily differ with size.",
                "Cross-size initialization uses crops of one stored canvas; different dimensions/parity prevent identical full tensors.",
                "Square16/circle19 has a three-pixel area mismatch (-1.171875%) and a half-pixel nominal center-parity difference."]}
    save_report(args.out,report)
    rows,patches=[],{}
    start=time.perf_counter()
    with mock_patch.object(untargeted,"apply_eot",side_effect=RuntimeError("EOT forbidden in these ablations")):
        for case in CASES:
            shape,size,placement=case
            name=f"{shape}_{size}_{placement}"
            log(f"BEGIN {name}: steps={args.steps}, Adam lr={args.lr}, active_area={int(patch_mask(size,shape).sum())}")
            value,evidence=optimize(model,train,replay,size,shape,placement,steps=args.steps,lr=args.lr,device=device,log=log)
            require(state_sha(model)==model_before, "Frozen model parameters or buffers changed")
            path=args.out/f"patch_{name}.pt"
            require(not path.exists(), "Refusing to overwrite existing optimized patch")
            torch.save(value,path)
            evidence.update({"file":path.name,"file_sha256":file_sha(path),"tensor_sha256":tensor_sha(value),
                "shape":list(value.shape),"dtype":str(value.dtype),"min":value.min().item(),"max":value.max().item(),
                "effective_area":int(patch_mask(size,shape).sum()),"model_unchanged":True})
            report["training"][name]=evidence
            patches[name]=value
            for test_placement in (("random","fixed") if shape=="square" else ("random",)):
                row,validation=evaluate_patch(model,test,clean,replay,value,case,test_placement,args,log)
                rows.append(row)
                report["evaluations"].append(validation)
            if len(patches)<=4:
                placement_rows=[r for r in rows if r["Patch Shape"]=="square"]
                write_csv(args.out/"placement_results.csv",placement_rows,FIELDS)
                if len(patches)==4:
                    require(len(placement_rows)==8,"Expected two 2x2 placement tables")
                    plot_placement(placement_rows,args.out)
                    log("PLACEMENT_ABLATION_COMPLETE: both sizes, both training placements, both evaluation placements")
            save_report(args.out,report)
    shape_rows=make_shape_rows(rows)
    write_csv(args.out/"shape_results.csv",shape_rows,SHAPE_FIELDS)
    plot_shape(shape_rows,args.out)
    plot_patches(patches,args.out)
    require(state_sha(model)==model_before,"Model state changed")
    require(file_sha(args.weights)==report["weights_sha256"],"Weights file changed")
    require(file_sha(args.out/"replay_plan.pt")==report["replay_file_sha256"],"Replay file changed")
    require(all(file_sha(ROOT/n)==digest for n,digest in report["source_files_sha256"].items()),"Existing source changed")
    report["placement_results"]=[r for r in rows if r["Patch Shape"]=="square"]
    report["shape_results"]=shape_rows
    report["model_state_sha256_after"]=state_sha(model)
    report["validation"]={"model_parameters_and_buffers_unchanged":True,"source_files_unchanged":True,
        "weights_unchanged":True,"all_test_replays_identical":True,"all_patch_ranges_valid":True,
        "all_step_patch_gradients_finite_nonzero":True,"no_rotation_scaling":True,
        "training_replay_shared":True,"initialization_shared_same_size":True}
    report["experiment_seconds"]=time.perf_counter()-start
    report["training_seconds"]=sum(v["seconds"] for v in report["training"].values())
    report["evaluation_seconds"]=sum(v["seconds"] for v in report["evaluations"])
    report["peak_cuda_allocated_bytes"]=torch.cuda.max_memory_allocated(device) if device.type=="cuda" else None
    report["completed_utc"]=datetime.now(timezone.utc).isoformat()
    report["status"]="PASSED"
    save_report(args.out,report)
    log(f"ABLATION_PASSED: {len(patches)} independently trained patches, {args.steps} steps each; "
        f"12 unique full-test conditions, 24 full evaluation passes; experiment_seconds={report['experiment_seconds']:.2f}")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data",type=Path,default=ROOT/"data")
    parser.add_argument("--weights",type=Path,default=untargeted.WEIGHTS)
    parser.add_argument("--out",type=Path,default=ROOT/"outputs/ablation")
    parser.add_argument("--device",default="cpu",choices=("cpu","cuda"))
    parser.add_argument("--threads",type=int,default=4)
    parser.add_argument("--steps",type=int,default=3000)
    parser.add_argument("--lr",type=float,default=.05)
    parser.add_argument("--prepare-cpu",action="store_true")
    args=parser.parse_args()
    require(args.steps>0 and args.lr>0 and args.threads>0,"Positive steps, lr, threads required")
    if args.prepare_cpu:
        require(not args.out.exists(),"Existing output directory must not be overwritten")
        # prepare_cpu_reference owns creation so its no-overwrite guard remains atomic.
        messages=[]
        prepare_cpu_reference(args,lambda message:(messages.append(message),print(message,flush=True)))
        (args.out/"cpu_reference.log").write_text("\n".join(messages)+"\n")
    else:
        require(args.out.is_dir(),"Run --prepare-cpu before training")
        with (args.out/"test.log").open("x",buffering=1) as stream:
            def log(message):
                print(message,flush=True)
                stream.write(message+"\n")
            try:
                log(f"Command: python ablation.py --device {args.device} --threads {args.threads} --steps {args.steps} --lr {args.lr}")
                configure(args.device,args.threads)
                log("Environment: "+json.dumps(environment(torch.device(args.device))))
                run_experiments(args,log)
            except Exception:
                import traceback
                stream.write(traceback.format_exc())
                raise


if __name__=="__main__":
    main()
