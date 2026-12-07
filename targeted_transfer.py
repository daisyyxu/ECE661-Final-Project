"""Full-test transfer of Member 2's 40 targeted patches; inference only.

Primary ASR matches Member 2 (all non-target true labels). The additional
conditional ASR uses this destination model's clean-correct non-target subset.
No training functions or pandas dependency are imported from targeted.py.
"""
from __future__ import annotations

import argparse
import ast
import csv
from datetime import datetime, timezone
import hashlib
import itertools
import json
import os
from pathlib import Path
import platform
import statistics
import time
from unittest.mock import patch as mock_patch

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import torch
import torchvision
from torch.utils.data import SequentialSampler

import transfer
import untargeted
from dataset import CIFAR10_CLASSES, CIFAR10_MEAN, CIFAR10_STD, create_dataloaders, normalize_for_classifier

ROOT=Path(__file__).resolve().parent
MANIFEST=ROOT/"docs/TARGETED_TRANSFER_INPUTS.json"
SIZES=(3,5,7,16)
PLACEMENTS=("random","fixed")
KINDS=("optimized","noise","real")
DESTINATIONS=("vgg16_bn","densenet121")
LABELS=transfer.LABELS
FIELDS=["Source Model","Target Model","Target Class","Target Name","Patch Size","Patch Type","Placement",
        "Clean Accuracy","Patched Accuracy","ASR Numerator","ASR Denominator","Targeted ASR (%)",
        "Conditional ASR Numerator","Conditional ASR Denominator","Conditional Targeted ASR (%)","Clean Target Rate (%)"]
BASELINE_NOTE=("Historical baseline tensors/hashes were not published. This run regenerates the exact source "
               "CPU generation rules, records hashes and real-crop provenance, and verifies them across environments.")


def require(value,message):
    if not value:
        raise RuntimeError(message)


def source_metric(path=ROOT/"targeted.py"):
    """Compile only the inspected upstream metric; never execute its main/imports.

    targeted.py imports pandas for training/result export. AST extraction reuses
    its unchanged targeted_score definition without installing training-only
    dependencies or importing an executable training entry point.
    """
    tree=ast.parse(Path(path).read_text())
    functions=[node for node in tree.body if isinstance(node,ast.FunctionDef) and node.name=="targeted_score"]
    require(len(functions)==1 and not functions[0].decorator_list,"Expected one undecorated source metric")
    namespace={"torch":torch}
    exec(compile(ast.Module(body=functions,type_ignores=[]),str(path),"exec"),namespace)
    return namespace["targeted_score"]


def input_hashes():
    manifest=json.loads(MANIFEST.read_text())
    for group in ("member2_files","shared_sources"):
        for name,digest in manifest[group].items():
            require(transfer.sha256_file(ROOT/name)==digest,"Pinned input changed: "+name)
    names=[*manifest["member2_files"],*manifest["shared_sources"],"targeted_transfer.py",
           "test_targeted_transfer.py","docs/TARGETED_TRANSFER_INPUTS.json"]
    return {name:transfer.sha256_file(ROOT/name) for name in names}


def validate_source():
    hashes=input_hashes()
    source=json.loads((ROOT/"outputs/targeted/results.json").read_text())
    settings=source["settings"]
    require(settings["batch_size"]==128 and settings["seed"]==661 and settings["baseline_pool"]==100 and
            settings["eval_limit"] is None,"Source evaluation protocol differs")
    records=source["results"]
    keys={(row["size"],row["target_class"],row["placement"],row["kind"]) for row in records}
    expected=set(itertools.product(SIZES,range(10),PLACEMENTS,KINDS))
    require(len(records)==len(keys)==240 and keys==expected,"Expected 240 complete distinct source records")
    csv_rows=list(csv.DictReader((ROOT/"outputs/targeted/asr_summary.csv").open()))
    require(len(csv_rows)==240,"Source CSV is incomplete")
    lookup={(int(row["size"]),int(row["target_class"]),row["placement"],row["kind"]):row for row in csv_rows}
    require(set(lookup)==keys,"Source CSV and JSON keys differ")
    for row in records:
        key=(row["size"],row["target_class"],row["placement"],row["kind"])
        require(row["model"]=="resnet18" and row["target_name"]==CIFAR10_CLASSES[row["target_class"]],"Source model/class mismatch")
        require(row["n_non_target"]==9000 and 0<row["n_correct_non_target"]<=9000,"Invalid source denominators")
        require(abs(row["asr"]-row["n_success"]/9000)<1e-12,"Invalid source ASR counts")
        for field in ("asr","conditional_asr","clean_acc","patched_acc","n_success","n_non_target","n_correct_non_target"):
            require(abs(float(lookup[key][field])-row[field])<1e-12,"Source CSV/JSON metric mismatch")
    learned,metadata={},{}
    for size,target in itertools.product(SIZES,range(10)):
        name=CIFAR10_CLASSES[target]
        path=ROOT/f"outputs/targeted/patch_{name}_{size}.pt"
        value=torch.load(path,map_location="cpu",weights_only=True)
        require(isinstance(value,torch.Tensor) and tuple(value.shape)==(3,size,size) and value.dtype==torch.float32,
                "Invalid targeted patch format: "+path.name)
        require(bool(torch.isfinite(value).all()) and value.min()>=0 and value.max()<=1,"Invalid patch pixels")
        history=list(csv.DictReader((ROOT/f"outputs/targeted/history_{name}_{size}.csv").open()))
        require(int(history[-1]["step"])==3000,"Incomplete source training history")
        learned[(size,target)]=value
        metadata[f"{target}:{size}"]={"file":str(path.relative_to(ROOT)),"file_sha256":transfer.sha256_file(path),
            "tensor_sha256":transfer.tensor_sha(value),"shape":list(value.shape),"dtype":str(value.dtype),
            "min":value.min().item(),"max":value.max().item(),"history_final_step":3000}
    require(len(list((ROOT/"outputs/targeted").glob("patch_*.pt")))==40,"Unexpected targeted patch count")
    return source,learned,metadata,hashes


def configure(name,threads):
    torch.set_num_threads(threads)
    torch.manual_seed(661)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=True
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cuda.matmul.allow_tf32=False
    device=torch.device(name)
    if device.type=="cuda":
        require(torch.cuda.is_available(),"CUDA unavailable")
        device=torch.device("cuda",0)
        torch.cuda.set_per_process_memory_fraction(.20,device)
    return device


def environment(device):
    return {"python":platform.python_version(),"torch":torch.__version__,"torchvision":torchvision.__version__,
            "platform":platform.platform(),"device":str(device),"threads":torch.get_num_threads(),
            "cuda_build":torch.version.cuda,"device_name":torch.cuda.get_device_name(device) if device.type=="cuda" else "CPU",
            "mixed_precision":False,"tf32":False,"deterministic_algorithms":True}


def load_data(path):
    require(tuple(CIFAR10_MEAN)==(.4914,.4822,.4465) and tuple(CIFAR10_STD)==(.2471,.2435,.2616),"Normalization differs")
    loaders=create_dataloaders(path,batch_size=128,num_workers=0,download=False,pin_memory=False)
    test=loaders.test_evaluation
    require(len(test.dataset)==10000 and len(loaders.patch_optimization.dataset)==50000,"Wrong CIFAR-10 counts")
    require(isinstance(test.sampler,SequentialSampler) and test.batch_size==128 and not test.drop_last,"Test ordering/batching differs")
    require(isinstance(test.dataset.transform,torchvision.transforms.ToTensor) and
            isinstance(loaders.patch_optimization.dataset.transform,torchvision.transforms.ToTensor),"Expected raw ToTensor-only pixels")
    # Cache the existing loader outputs, preserving all 79 batch boundaries.
    # predict() and patch.py remain unchanged, including CPU geometry/RNG.
    batches=list(test)
    labels=torch.cat([y for _,y in batches])
    require(len(batches)==79 and len(batches[-1][1])==16 and torch.equal(labels,torch.tensor(test.dataset.targets)),"Incomplete/shuffled cache")
    require(all(x.shape[1:]==(3,32,32) and x.dtype==torch.float32 and x.min()>=0 and x.max()<=1 for x,_ in batches),"Invalid raw pixels")
    all_pools,meta=transfer.build_patches(loaders.patch_optimization.dataset,ROOT/"outputs/untargeted",661,100)
    pools={size:{kind:all_pools[size][kind] for kind in ("noise","real")} for size in SIZES}
    baseline_meta={size:{"baseline_seed":item["baseline_seed"],"baseline_pool":item["baseline_pool"],
                        "real_crops":item["real_crops"],"patches":{kind:item["patches"][kind] for kind in ("noise","real")}}
                   for size,item in meta.items()}
    protocol=transfer.check_protocol(batches,all_pools,661)
    data_meta={"test_image_array_sha256":hashlib.sha256(test.dataset.data.tobytes()).hexdigest(),
               "test_preprocessed_tensor_sha256":transfer.tensor_sha(torch.cat([x for x,_ in batches])),
               "train_image_array_sha256":hashlib.sha256(loaders.patch_optimization.dataset.data.tobytes()).hexdigest(),
               "test_labels_sha256":transfer.tensor_sha(labels),"test_count":10000,"train_count":50000,
               "test_batch_sizes":[len(y) for _,y in batches],"protocol_validation":protocol}
    return batches,labels,pools,baseline_meta,data_meta


def prediction_key(model,size,placement,kind,target):
    return f"{model}:{size}:{placement}:{kind}:"+(str(target) if kind=="optimized" else "shared")


def predict_full(model,batches,labels,device,value=None,placement="random",capture_logits=False):
    start=time.perf_counter()
    chunks=[]
    hook=None
    if capture_logits:
        hook=model.register_forward_hook(lambda module,inputs,output:chunks.append(output.detach().cpu()))
    try:
        predicted,current=untargeted.predict(model,batches,device,lambda:None,patch=value,placement=placement,seed=661,limit=None)
    finally:
        if hook is not None:hook.remove()
    require(len(predicted)==10000 and torch.equal(current,labels),"Full ordered test evaluation required")
    require(not model.training and all(not p.requires_grad and p.grad is None for p in model.parameters()),"Model is not frozen/eval")
    return predicted,torch.cat(chunks) if capture_logits else None,time.perf_counter()-start


def metric_row(metric,model,size,target,placement,kind,clean,patched,labels):
    original=metric(clean,patched,labels,target)
    non_target=labels!=target
    eligible=(clean==labels)&non_target
    numerator=int((non_target&(patched==target)).sum())
    denominator=int(non_target.sum())
    conditional_numerator=int((eligible&(patched==target)).sum())
    conditional_denominator=int(eligible.sum())
    require(denominator==9000 and conditional_denominator>0,"Invalid targeted denominators")
    require(original["n_success"]==numerator and original["n_non_target"]==denominator and
            original["n_correct_non_target"]==conditional_denominator and
            abs(original["asr"]-numerator/denominator)<1e-12 and
            abs(original["conditional_asr"]-conditional_numerator/conditional_denominator)<1e-7,"Source metric mismatch")
    row={"Source Model":"ResNet18","Target Model":LABELS[model],"Target Class":target,"Target Name":CIFAR10_CLASSES[target],
         "Patch Size":size,"Patch Type":kind,"Placement":placement,"Clean Accuracy":int((clean==labels).sum())/100,
         "Patched Accuracy":int((patched==labels).sum())/100,"ASR Numerator":numerator,"ASR Denominator":denominator,
         "Targeted ASR (%)":100*numerator/denominator,"Conditional ASR Numerator":conditional_numerator,
         "Conditional ASR Denominator":conditional_denominator,
         "Conditional Targeted ASR (%)":100*conditional_numerator/conditional_denominator,
         "Clean Target Rate (%)":100*int((non_target&(clean==target)).sum())/denominator}
    return row,original


def aggregate(rows,group_fields):
    groups={}
    for row in rows:groups.setdefault(tuple(row[field] for field in group_fields),[]).append(row)
    result=[]
    for key,items in groups.items():
        primary_num=sum(r["ASR Numerator"] for r in items); primary_den=sum(r["ASR Denominator"] for r in items)
        conditional_num=sum(r["Conditional ASR Numerator"] for r in items); conditional_den=sum(r["Conditional ASR Denominator"] for r in items)
        result.append({**dict(zip(group_fields,key)),"Number of Configurations":len(items),
            "Number of Target Classes":len({r["Target Class"] for r in items}),
            "Number of Patch Sizes":len({r["Patch Size"] for r in items}),
            "Macro Targeted ASR (%)":statistics.mean(r["Targeted ASR (%)"] for r in items),
            "Macro Conditional Targeted ASR (%)":statistics.mean(r["Conditional Targeted ASR (%)"] for r in items),
            "Pooled ASR Numerator":primary_num,"Pooled ASR Denominator":primary_den,
            "Micro Targeted ASR (%)":100*primary_num/primary_den,
            "Pooled Conditional ASR Numerator":conditional_num,"Pooled Conditional ASR Denominator":conditional_den,
            "Micro Conditional Targeted ASR (%)":100*conditional_num/conditional_den})
    return result


def validate_baseline_identities(rows,scores):
    """Audit target-independent predictions using exact count identities.

    Summing primary successes across all 10 targets counts each misclassified
    image exactly once. Conditional denominators sum to 9 * clean-correct.
    These checks catch target-mask/denominator/cache inconsistencies.
    """
    lookup={tuple(item["key"]):item["metrics"] for item in scores}
    groups={}
    for row in rows:
        if row["Patch Type"] in ("noise","real"):
            groups.setdefault((row["Patch Size"],row["Placement"],row["Patch Type"]),[]).append(row)
    for (size,placement,kind),items in groups.items():
        require(len(items)==10 and {r["Target Class"] for r in items}==set(range(10)),"Incomplete baseline target group")
        clean_correct=round(items[0]["Clean Accuracy"]*100)
        patched_correct=round(items[0]["Patched Accuracy"]*100)
        require(all(round(r["Patched Accuracy"]*100)==patched_correct for r in items),"Shared baseline predictions differ")
        require(sum(r["ASR Numerator"] for r in items)==10000-patched_correct,"Primary baseline count identity failed")
        require(sum(r["Conditional ASR Denominator"] for r in items)==9*clean_correct,"Conditional baseline denominator identity failed")
        expected=round(lookup[(size,items[0]["Target Class"],placement,kind)]["untargeted_asr"]*clean_correct)
        require(sum(r["Conditional ASR Numerator"] for r in items)==expected,"Conditional baseline success identity failed")
    return len(groups)


def save_json(path,data):
    path.write_text(json.dumps(data,indent=2)+"\n")


def save_csv(path,rows,fields=None):
    with path.open("w",newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=fields or list(rows[0]))
        writer.writeheader();writer.writerows(rows)


def prepare_cpu(args,log):
    start=time.perf_counter()
    require(not args.out.exists(),"Refusing to overwrite existing targeted-transfer output")
    device=configure("cpu",args.threads)
    source,learned,patch_meta,hashes=validate_source()
    batches,labels,pools,baselines,data_meta=load_data(args.data)
    args.out.mkdir(parents=True)
    reference={}
    metadata={"environment":environment(device),"input_files_sha256":hashes,"models":{},"patches":patch_meta,
              "baselines":baselines,"data":data_meta,"member2_commit":json.loads(MANIFEST.read_text())["member2_commit"],
              "source_record_count":len(source["results"]),"source_patch_count":len(learned),
              "source_last_resume_settings":{k:source["settings"][k] for k in
                 ("sizes","targets","steps","lr","batch_size","seed","baseline_pool","eval_limit","device")}}
    for name in (*DESTINATIONS,"resnet18"):
        model,weights=transfer.load_classifier(name,args.weights,device)
        before=transfer.state_sha(model)
        clean,logits,elapsed=predict_full(model,batches,labels,device,capture_logits=True)
        require(before==transfer.state_sha(model),"CPU model state changed")
        reference[name]={"predictions":clean,"logits":logits}
        metadata["models"][name]={"weights":weights,"clean_correct":int((clean==labels).sum()),
            "clean_accuracy_percent":int((clean==labels).sum())/100,"seconds":elapsed,
            "clean_prediction_sha256":transfer.tensor_sha(clean),"state_sha256":before}
        log(f"CPU CLEAN {LABELS[name]}: {int((clean==labels).sum())}/10000={int((clean==labels).sum())/100:.2f}%; strict/eval/frozen")
        del model
    torch.save(reference,args.out/"cpu_reference.pt")
    metadata["cpu_reference_tensor_sha256"]=transfer.sha256_file(args.out/"cpu_reference.pt")
    metadata["seconds"]=time.perf_counter()-start
    require(input_hashes()==hashes,"Pinned inputs changed during CPU preflight")
    save_json(args.out/"cpu_reference.json",metadata)
    log("CPU_PREFLIGHT_PASSED: 40 patches, 240 complete source rows, all clean models, all-size real-pixel overlay oracle, no downloads")


def initialize_phase(args,log):
    device=configure(args.device,args.threads)
    reference_meta=json.loads((args.out/"cpu_reference.json").read_text())
    source,learned,patches,hashes=validate_source()
    require(hashes==reference_meta["input_files_sha256"],"Inputs differ from CPU preflight")
    require(transfer.sha256_file(args.out/"cpu_reference.pt")==reference_meta["cpu_reference_tensor_sha256"],"CPU reference changed")
    reference=torch.load(args.out/"cpu_reference.pt",map_location="cpu",weights_only=True)
    batches,labels,pools,baselines,data_meta=load_data(args.data)
    require(baselines==reference_meta["baselines"] and data_meta==reference_meta["data"],"Baseline pixels/data/positions differ across environments")
    log("Environment: "+json.dumps(environment(device)))
    log("BASELINE_PREFLIGHT_PASSED: CPU hashes, 100-patch pools, seeded real-crop provenance, same 79 ordered batches")
    return device,reference_meta,reference,source,learned,patches,hashes,batches,labels,pools


def clean_in_phase(name,args,device,reference,batches,labels,log):
    model,weights=transfer.load_classifier(name,args.weights,device)
    before=transfer.state_sha(model)
    clean,logits,elapsed=predict_full(model,batches,labels,device,capture_logits=True)
    maximum=(logits-reference[name]["logits"]).abs().max().item()
    differences=int((clean!=reference[name]["predictions"]).sum())
    require(maximum<.001,"CPU/experiment full-clean logits differ beyond tolerance")
    metadata={"weights":weights,"state_sha256_before":before,"clean_correct":int((clean==labels).sum()),
        "clean_accuracy_percent":int((clean==labels).sum())/100,"clean_seconds":elapsed,
        "clean_prediction_sha256":transfer.tensor_sha(clean),"cpu_logit_max_abs_difference":maximum,
        "cpu_clean_prediction_differences":differences,"eval_mode":True,"all_parameters_frozen":True}
    log(f"CLEAN {LABELS[name]}: {metadata['clean_correct']}/10000={metadata['clean_accuracy_percent']:.2f}%; "
        f"CPU prediction differences={differences}, full-logit max difference={maximum:.3g}")
    return model,clean,metadata


def evaluate_model(name,model,clean,batches,labels,device,learned,pools,log):
    metric=source_metric()
    rows,inferences,scores=[],[],[]
    for size in SIZES:
        for placement in PLACEMENTS:
            baselines={}
            for kind in ("noise","real"):
                prediction,_,elapsed=predict_full(model,batches,labels,device,pools[size][kind],placement)
                baselines[kind]=prediction
                inferences.append({"key":prediction_key(name,size,placement,kind,0),"test_images":10000,
                    "seconds":elapsed,"prediction_sha256":transfer.tensor_sha(prediction),"shared_across_targets":True})
            for target in range(10):
                optimized=learned[(size,target)]
                prediction,_,elapsed=predict_full(model,batches,labels,device,optimized,placement)
                inferences.append({"key":prediction_key(name,size,placement,"optimized",target),"test_images":10000,
                    "seconds":elapsed,"prediction_sha256":transfer.tensor_sha(prediction),"shared_across_targets":False})
                if size==7 and target==3 and placement=="random":
                    again,_,repeat_seconds=predict_full(model,batches,labels,device,optimized,placement)
                    require(torch.equal(prediction,again),"Seed-661 complete inference replay differs")
                    inferences.append({"key":prediction_key(name,size,placement,"optimized",target)+":repeat",
                        "test_images":10000,"seconds":repeat_seconds,"prediction_sha256":transfer.tensor_sha(again),"repeat_identical":True})
                for kind in KINDS:
                    patched=prediction if kind=="optimized" else baselines[kind]
                    row,score=metric_row(metric,name,size,target,placement,kind,clean,patched,labels)
                    rows.append(row);scores.append({"key":[size,target,placement,kind],"metrics":score})
                log(f"EVAL {LABELS[name]} target={CIFAR10_CLASSES[target]} S={size} {placement}: "
                    f"optimized={rows[-3]['Targeted ASR (%)']:.4f}% ({rows[-3]['ASR Numerator']}/9000), "
                    f"conditional={rows[-3]['Conditional Targeted ASR (%)']:.4f}% "
                    f"({rows[-3]['Conditional ASR Numerator']}/{rows[-3]['Conditional ASR Denominator']}); full n=10000")
    require(len(rows)==240 and len(inferences)==97,"Model evaluation matrix is incomplete")
    require(validate_baseline_identities(rows,scores)==16,"Baseline matrix identities incomplete")
    return rows,inferences,scores


def compare_source(rows,original):
    lookup={(r["size"],r["target_class"],r["placement"],r["kind"]):r for r in original}
    differences=[]
    for row in rows:
        key=(row["Patch Size"],row["Target Class"],row["Placement"],row["Patch Type"])
        old=lookup[key]
        old_counts={"primary_numerator":old["n_success"],"primary_denominator":old["n_non_target"],
            "conditional_numerator":round(old["conditional_asr"]*old["n_correct_non_target"]),
            "conditional_denominator":old["n_correct_non_target"],"clean_correct":round(old["clean_acc"]*10000),
            "patched_correct":round(old["patched_acc"]*10000)}
        current={"primary_numerator":row["ASR Numerator"],"primary_denominator":row["ASR Denominator"],
            "conditional_numerator":row["Conditional ASR Numerator"],"conditional_denominator":row["Conditional ASR Denominator"],
            "clean_correct":round(row["Clean Accuracy"]*100),"patched_correct":round(row["Patched Accuracy"]*100)}
        if current!=old_counts:
            differences.append({"key":list(key),"published_counts":old_counts,"rerun_counts":current,
                "primary_difference_percentage_points":row["Targeted ASR (%)"]-100*old["asr"],
                "conditional_difference_percentage_points":row["Conditional Targeted ASR (%)"]-100*old["conditional_asr"]})
    return {"compared_configurations":len(rows),"matching_configurations":len(rows)-len(differences),
            "all_counts_match":not differences,"differences":differences,
            "note":"Conditional published integer counts reconstructed from float32 rate times its recorded denominator."}


def verify_unchanged(hashes,learned,patch_meta,pools,baseline_meta):
    require(input_hashes()==hashes,"Pinned source files/patches changed")
    for (size,target),value in learned.items():
        require(transfer.tensor_sha(value)==patch_meta[f"{target}:{size}"]["tensor_sha256"],"Targeted patch pixels changed")
    for size in SIZES:
        for kind in ("noise","real"):
            require(transfer.tensor_sha(pools[size][kind])==baseline_meta[str(size)]["patches"][kind]["tensor_sha256"],"Baseline pixels changed")


def run_source(args,log):
    start=time.perf_counter()
    require(not (args.out/"source_reproduction.json").exists(),"Source reproduction evidence already exists")
    device,cpu,reference,source,learned,patch_meta,hashes,batches,labels,pools=initialize_phase(args,log)
    model,clean,metadata=clean_in_phase("resnet18",args,device,reference,batches,labels,log)
    with mock_patch.object(untargeted,"apply_eot",side_effect=RuntimeError("Evaluation EOT is forbidden")):
        rows,inferences,scores=evaluate_model("resnet18",model,clean,batches,labels,device,learned,pools,log)
    after=transfer.state_sha(model)
    require(after==metadata["state_sha256_before"],"Source model parameters/buffers changed")
    metadata.update({"state_sha256_after":after,"parameters_and_buffers_unchanged":True})
    comparison=compare_source(rows,source["results"])
    verify_unchanged(hashes,learned,patch_meta,pools,cpu["baselines"])
    report={"status":"PASSED","environment":environment(device),"model":metadata,
        "input_files_sha256":hashes,"source_record_count":240,"rows":rows,"source_function_scores":scores,
        "inferences":inferences,"comparison":comparison,"seconds":time.perf_counter()-start,
        "baseline_note":BASELINE_NOTE,"member2_commit":cpu["member2_commit"]}
    save_json(args.out/"source_reproduction.json",report)
    log(f"SOURCE_REPRODUCTION_COMPLETE: {comparison['matching_configurations']}/240 configurations match all published counts; "
        f"97 full patched inferences including one exact replay; {report['seconds']:.2f}s")


def plot_results(rows,source_rows,out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    primary="Targeted ASR (%)"
    fig,axes=plt.subplots(2,2,figsize=(10,9),sharey=True)
    for row,model in zip(axes,("VGG16-BN","DenseNet121")):
        for ax,placement in zip(row,PLACEMENTS):
            matrix=[[next(r[primary] for r in rows if r["Target Model"]==model and r["Target Class"]==target and
                          r["Patch Size"]==size and r["Patch Type"]=="optimized" and r["Placement"]==placement)
                     for size in SIZES] for target in range(10)]
            im=ax.imshow(matrix,vmin=0,vmax=100,cmap="viridis",aspect="auto")
            for i,values in enumerate(matrix):
                for j,value in enumerate(values):ax.text(j,i,f"{value:.1f}",ha="center",va="center",fontsize=8,color="black" if value>60 else "white")
            ax.set(title=f"{model} | {placement}",xticks=range(4),xticklabels=SIZES,yticks=range(10),yticklabels=CIFAR10_CLASSES,
                   xlabel="Patch side length")
    fig.suptitle("Targeted patch transfer | individual target classes\nMember 2 ASR: all non-target true labels; denominator 9,000")
    fig.tight_layout(rect=(0,0,.91,.94))
    bar=fig.add_axes([.93,.13,.018,.69]);fig.colorbar(im,cax=bar,label="Targeted ASR (%)")
    fig.savefig(out/"targeted_transfer_heatmap.png",dpi=180);plt.close(fig)
    summary=aggregate(rows,["Target Model","Patch Size","Placement","Patch Type"])
    colors={"optimized":"#c53e35","noise":"#377eb8","real":"#459666"}
    fig,axes=plt.subplots(2,2,figsize=(10,7),sharex=True,sharey=True)
    maximum=max(r["Macro Targeted ASR (%)"] for r in summary)
    for row,model in zip(axes,("VGG16-BN","DenseNet121")):
        for ax,placement in zip(row,PLACEMENTS):
            for kind in KINDS:
                values=[next(r["Macro Targeted ASR (%)"] for r in summary if r["Target Model"]==model and r["Patch Size"]==size and r["Placement"]==placement and r["Patch Type"]==kind) for size in SIZES]
                ax.plot(SIZES,values,"o-",color=colors[kind],label={"optimized":"Optimized on ResNet18","noise":"Random noise","real":"Real-image crops"}[kind])
            ax.set(title=f"{model} | {placement}",xticks=SIZES,xlabel="Patch side length",ylim=(0,min(100,max(10,maximum*1.18))))
            ax.grid(alpha=.25)
        row[0].set_ylabel("Macro targeted ASR (%)")
    axes[0,0].legend(fontsize=8)
    fig.suptitle("Targeted transfer versus baselines\nArithmetic mean across 10 target classes; Member 2 metric")
    fig.tight_layout();fig.savefig(out/"targeted_transfer_vs_size.png",dpi=180);plt.close(fig)
    combined=aggregate(source_rows+rows,["Target Model","Patch Size","Placement","Patch Type"])
    fig,axes=plt.subplots(1,2,figsize=(10,4),sharey=True)
    for ax,placement in zip(axes,PLACEMENTS):
        for model,color,style in (("ResNet18","#555555","s--"),("VGG16-BN","#784ba7","o-"),("DenseNet121","#df873c","^-")):
            values=[next(r["Macro Targeted ASR (%)"] for r in combined if r["Target Model"]==model and r["Patch Size"]==size and r["Placement"]==placement and r["Patch Type"]=="optimized") for size in SIZES]
            ax.plot(SIZES,values,style,color=color,label=model+(" source rerun" if model=="ResNet18" else ""))
        ax.set(title=f"{placement} placement",xlabel="Patch side length",xticks=SIZES,ylim=(0,100));ax.grid(alpha=.25)
    axes[0].set_ylabel("Macro targeted ASR (%)");axes[0].legend(fontsize=8)
    fig.suptitle("Source versus transferred targeted patches\nMean across 10 targets; all non-target true labels (Member 2 metric)")
    fig.tight_layout();fig.savefig(out/"targeted_transfer_comparison.png",dpi=180);plt.close(fig)


def run_transfer(args,log):
    start=time.perf_counter()
    require(not (args.out/"targeted_transfer_results.json").exists(),"Existing transfer results must not be overwritten")
    source_report=json.loads((args.out/"source_reproduction.json").read_text())
    require(source_report["status"]=="PASSED","Source preflight did not complete")
    require(source_report["comparison"]["all_counts_match"] or args.allow_source_difference,
            "Source reproduction differences require review and explicit --allow-source-difference")
    device,cpu,reference,source,learned,patch_meta,hashes,batches,labels,pools=initialize_phase(args,log)
    require(source_report["input_files_sha256"]==hashes,"Source preflight used different inputs")
    report={"status":"RUNNING","started_utc":datetime.now(timezone.utc).isoformat(),"environment":environment(device),
        "commits":{k:v for k,v in json.loads(MANIFEST.read_text()).items() if k.endswith("commit")},
        "settings":{"batch_size":128,"shuffle":False,"seed":661,"test_count":10000,"sizes":list(SIZES),
                    "targets":list(range(10)),"placements":list(PLACEMENTS),"patch_types":list(KINDS),
                    "mean":list(CIFAR10_MEAN),"std":list(CIFAR10_STD),"rotation":False,"scaling":False,
                    "fixed":"bottom-right (32-S,32-S)","random":"fresh CPU generator seed661; torch.randint(33-S,(B,2)) per batch",
                    "baseline_pool":100,"baseline_seed":"661+size","baseline_assignment":"test image index modulo 100"},
        "metric_definitions":{"primary":"Member 2: count(y != target AND patched_prediction == target) / count(y != target)",
                              "conditional":"count(clean_prediction == y AND y != target AND patched_prediction == target) / count(clean_prediction == y AND y != target)",
                              "csv_units":"percentages; exact integer numerators and denominators included",
                              "macro":"equal-weight arithmetic mean of configuration ASRs; group fields/counts explicit",
                              "micro":"sum of configuration numerators / sum of denominators; samples reused across target classes"},
        "cpu_reference":cpu,"source_reproduction":source_report,"input_files_sha256_before":hashes,
        "models":{},"inferences":[],"rows":[],"source_function_scores":[],"allow_source_difference":args.allow_source_difference,
        "limitations":["Single source patch per target/size and one placement seed; no confidence intervals.",BASELINE_NOTE,
            "Source docs retain an outdated 32-patch progress table; all 40 files and all 240 Cartesian records were verified.",
            "Source settings sizes/targets describe the final resumed subset, not the full accumulated experiment matrix.",
            "Source patches were trained with EOT, but source and transfer evaluation use no rotation/scaling.",
            "Baselines are target-independent and reused across all 10 targets exactly as in Member 2; 480 rows are not 480 independent CNN runs.",
            "Primary ASR includes samples already misclassified on clean inputs; conditional ASR is reported separately.",
            "Conditional denominators depend on the destination model and target class; macro and micro averages differ.",
            "Cross-environment numerical differences are measured with full-clean logits and prediction vectors; actual device/versions are recorded."]}
    output=args.out/"targeted_transfer_results.json"
    save_json(output,report)
    with mock_patch.object(untargeted,"apply_eot",side_effect=RuntimeError("Evaluation EOT is forbidden")):
        for name in DESTINATIONS:
            model,clean,metadata=clean_in_phase(name,args,device,reference,batches,labels,log)
            rows,inferences,scores=evaluate_model(name,model,clean,batches,labels,device,learned,pools,log)
            after=transfer.state_sha(model)
            require(after==metadata["state_sha256_before"],"Destination parameters/buffers changed")
            metadata.update({"state_sha256_after":after,"parameters_and_buffers_unchanged":True})
            report["models"][name]=metadata
            report["rows"].extend(rows);report["inferences"].extend(inferences);report["source_function_scores"].extend(scores)
            save_json(output,report)
            log(f"MODEL_COMPLETE {LABELS[name]}: 240/240 full-test metric configurations; 96 distinct patch conditions plus one replay")
            del model
            if device.type=="cuda":torch.cuda.empty_cache()
    keys={(r["Target Model"],r["Target Class"],r["Patch Size"],r["Placement"],r["Patch Type"]) for r in report["rows"]}
    require(len(report["rows"])==len(keys)==480,"Expected 480 distinct transfer configurations")
    require(len(report["inferences"])==194 and all(i["test_images"]==10000 for i in report["inferences"]),"Incomplete inference coverage")
    verify_unchanged(hashes,learned,patch_meta,pools,cpu["baselines"])
    report["summary_by_size"]=aggregate(report["rows"],["Target Model","Patch Size","Placement","Patch Type"])
    report["summary_by_target_class"]=aggregate(report["rows"],["Target Model","Target Class","Target Name","Placement","Patch Type"])
    report["summary_by_model"]=aggregate(report["rows"],["Target Model","Placement","Patch Type"])
    report["source_summary_by_size"]=aggregate(source_report["rows"],["Target Model","Patch Size","Placement","Patch Type"])
    save_csv(args.out/"targeted_transfer_asr.csv",report["rows"],FIELDS)
    save_csv(args.out/"targeted_transfer_summary.csv",report["summary_by_size"])
    save_csv(args.out/"targeted_transfer_target_summary.csv",report["summary_by_target_class"])
    plot_results(report["rows"],source_report["rows"],args.out)
    report["status"]="PASSED"
    report["successful_configurations"]=480
    report["unique_patched_inference_conditions"]=192
    report["full_patched_inferences_including_replays"]=194
    report["validation"]={"all_40_patches_unchanged":True,"baseline_tensors_unchanged":True,
        "model_parameters_and_buffers_unchanged":True,"pinned_source_files_unchanged":True,"no_rotation_scaling":True,
        "all_conditions_use_10000_images":True,"destination_specific_clean_predictions":True,
        "all_32_target_baseline_count_identities_passed":True}
    report["input_files_sha256_after"]=input_hashes()
    report["transfer_seconds"]=time.perf_counter()-start
    report["cpu_preflight_seconds"]=cpu["seconds"]
    report["source_preflight_seconds"]=source_report["seconds"]
    report["total_phase_seconds"]=report["transfer_seconds"]+cpu["seconds"]+source_report["seconds"]
    report["completed_utc"]=datetime.now(timezone.utc).isoformat()
    save_json(output,report)
    log(f"TARGETED_TRANSFER_PASSED: 480/480 configurations, n=10000 each; 192 unique patch conditions, "
        f"194 full patched inferences including exact replays; transfer_seconds={report['transfer_seconds']:.2f}; "
        f"all_phase_seconds={report['total_phase_seconds']:.2f}; no training")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data",type=Path,default=ROOT/"data")
    parser.add_argument("--weights",type=Path,default=ROOT/"compatibility/vendor/PyTorch_CIFAR10/cifar10_models/state_dicts")
    parser.add_argument("--out",type=Path,default=ROOT/"outputs/targeted_transferability")
    parser.add_argument("--prepare-cpu",action="store_true")
    parser.add_argument("--phase",choices=("source","transfer"),default="transfer")
    parser.add_argument("--device",choices=("cpu","cuda"),default="cpu")
    parser.add_argument("--threads",type=int,default=4)
    parser.add_argument("--allow-source-difference",action="store_true")
    args=parser.parse_args()
    require(args.threads>0,"Positive thread count required")
    filename="cpu_reference.log" if args.prepare_cpu else ("source_reproduction.log" if args.phase=="source" else "test.log")
    if args.prepare_cpu:
        messages=[]
        prepare_cpu(args,lambda message:(messages.append(message),print(message,flush=True)))
        (args.out/filename).write_text("\n".join(messages)+"\n")
    else:
        require(args.out.is_dir(),"Prepare CPU reference before evaluation")
        with (args.out/filename).open("x",buffering=1) as stream:
            def log(message):
                print(message,flush=True);stream.write(message+"\n")
            try:
                log(f"Command: python targeted_transfer.py --phase {args.phase} --device {args.device} --threads {args.threads}")
                (run_source if args.phase=="source" else run_transfer)(args,log)
            except Exception:
                import traceback
                stream.write(traceback.format_exc());raise


if __name__=="__main__":
    main()
