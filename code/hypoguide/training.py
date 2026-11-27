import json
import math
from pathlib import Path
import random
import time

import torch
from torch.nn import functional as F

from .util import ROOT, read, write, sha, digest, source_hashes, resolve_data
from .tasks import Causal, State
from .model import ARCH, Predictor, batch, context_text


def examples(run_directory, required_split):
    folder = Path(run_directory)
    config = read(folder / "config.json")
    if config["split"] != required_split or config["strength"] or config["proposal"] != "llm" or config["mode"] != "step":
        raise ValueError("Training/calibration requires distinct unguided real-Qwen step collections")
    if not read(folder / "state.json")["complete"]:
        raise ValueError("Incomplete collection is not used for training")
    rows, case_ids, artifacts, outcome_counts = [], set(), {}, {"success":0,"failure":0}
    for case_folder in sorted((folder / "episodes").iterdir()):
        state = None
        for path in sorted(case_folder.glob("[0-9]*.json")):
            record = read(path)
            if state is None:
                state = State(Causal(record["case"]))
            if digest(record["before"]) != digest(state.snapshot()):
                raise ValueError("Training history replay differs")
            if record["error"]:
                raise ValueError("Failed transport/decode slots cannot be silently treated as supervised prefixes")
            context = context_text(record["before"])
            if context != record["generation"]["context"]:
                raise ValueError("Training context differs from generation-time state")
            outcome = state.observe(record["generation"]["response"])
            if digest(outcome) != digest(record["outcome"]):
                raise ValueError("Training label differs from public validator/seen history")
            label = float(outcome["new_valid"])
            outcome_counts["success" if label else "failure"] += 1
            prefixes = [s["prefix"]+s["text"] for s in record["generation"]["steps"]]
            # Quotes and final complete outputs are not useful guidance decisions.
            prefixes = [p for p in prefixes if len(p)>1 and not p.endswith('"')]
            for prefix in prefixes:
                rows.append({"context":context,"prefix":prefix,"label":label,
                             "weight":1/max(1,len(prefixes)),"case_id":record["case"]["id"]})
            case_ids.add(record["case"]["id"])
            artifacts[str(path.resolve())] = sha(path)
    if not rows:
        raise ValueError("No real prefix examples")
    return rows, case_ids, artifacts, outcome_counts


@torch.inference_mode()
def evaluate(model, rows, device, constant=None):
    predictions, labels, weights = [], [], []
    for offset in range(0,len(rows),64):
        part = rows[offset:offset+64]
        tokens,lengths = batch([(r["context"],r["prefix"]) for r in part], device)
        probabilities = torch.sigmoid(model(tokens,lengths)).cpu().tolist() if constant is None else [constant]*len(part)
        predictions.extend(probabilities)
        labels.extend(r["label"] for r in part)
        weights.extend(r["weight"] for r in part)
    denominator = sum(weights)
    brier = sum(w*(p-y)**2 for p,y,w in zip(predictions,labels,weights))/denominator
    log_loss = -sum(w*(y*math.log(max(1e-7,p))+(1-y)*math.log(max(1e-7,1-p))) for p,y,w in zip(predictions,labels,weights))/denominator
    return {"brier":brier,"log_loss":log_loss,"mean_prediction":sum(p*w for p,w in zip(predictions,weights))/denominator,
            "actual_success":sum(y*w for y,w in zip(labels,weights))/denominator}


def train(name, train_run, dev_run, epochs=12, batch_size=64, learning_rate=1e-3, seed=430083, device="cpu"):
    if Path(name).name != name:
        raise ValueError("Simple checkpoint name required")
    folder = ROOT / "checkpoints" / name
    if folder.exists():
        raise ValueError("Checkpoint directory exists; refusing overwrite")
    if epochs < 1 or batch_size < 1:
        raise ValueError("Positive epochs and batch size required")
    train_rows, train_ids, train_artifacts, train_counts = examples(train_run,"train")
    dev_rows, dev_ids, dev_artifacts, dev_counts = examples(dev_run,"dev")
    if train_ids & dev_ids:
        raise ValueError("Train/dev instance overlap")
    if not train_counts["success"] or not train_counts["failure"]:
        raise ValueError("No binary training signal; collect/diagnose before training")
    train_config,dev_config = read(Path(train_run)/"config.json"),read(Path(dev_run)/"config.json")
    if train_config["data_sha256"] != dev_config["data_sha256"]:
        raise ValueError("Train/dev collections use different data versions")
    _,manifest = resolve_data(train_config["data_sha256"])
    if set(manifest["splits"]["train"]["isomorphism_groups"]) & set(manifest["splits"]["dev"]["isomorphism_groups"]):
        raise ValueError("Train/dev isomorphism overlap")
    torch.set_num_threads(4)
    torch.manual_seed(seed)
    rng = random.Random(seed)
    model = Predictor().to(device)
    optimizer = torch.optim.Adam(model.parameters(),lr=learning_rate)
    folder.mkdir(parents=True)
    config = {"architecture":ARCH,"seed":seed,"epochs":epochs,"batch_size":batch_size,"learning_rate":learning_rate,
              "device":device,"train_run":str(Path(train_run).resolve()),"dev_run":str(Path(dev_run).resolve()),
              "train_artifacts":train_artifacts,"dev_artifacts":dev_artifacts,"data_sha256":digest(manifest),
              "source_hashes":source_hashes(),"train_counts":train_counts,"dev_counts":dev_counts,
              "train_prefixes":len(train_rows),"dev_prefixes":len(dev_rows),
              "train_cases":sorted(train_ids),"dev_cases":sorted(dev_ids),"parameters":sum(p.numel() for p in model.parameters())}
    write(folder/"config.json",config)
    constant = train_counts["success"]/sum(train_counts.values())
    baseline = evaluate(model,dev_rows,device,constant)
    initial = evaluate(model,dev_rows,device)
    def save_epoch(epoch, updates):
        payload = {"architecture":ARCH,"model":{k:v.detach().cpu() for k,v in model.state_dict().items()},
                   "training_config_sha256":digest(config),"epoch":epoch,"gradient_updates":updates}
        target = folder/f"epoch-{epoch:03d}.pt"
        temporary = target.with_suffix(".pt.tmp")
        torch.save(payload,temporary)
        temporary.replace(target)
        return target
    save_epoch(0,0)
    best, best_epoch, updates, history = float("inf"),0,0,[]
    started = time.perf_counter()
    for epoch in range(1,epochs+1):
        model.train()
        indices = list(range(len(train_rows)))
        rng.shuffle(indices)
        losses = []
        for offset in range(0,len(indices),batch_size):
            part = [train_rows[i] for i in indices[offset:offset+batch_size]]
            tokens,lengths = batch([(r["context"],r["prefix"]) for r in part],device)
            labels = torch.tensor([r["label"] for r in part],device=device)
            weights = torch.tensor([r["weight"] for r in part],device=device)
            # Equal complete-output weight, not equal length-biased trajectory weight.
            loss = (F.binary_cross_entropy_with_logits(model(tokens,lengths),labels,reduction="none")*weights).sum()/weights.sum()
            if not torch.isfinite(loss):
                raise ValueError("Nonfinite training loss")
            optimizer.zero_grad()
            loss.backward()
            grad = torch.nn.utils.clip_grad_norm_(model.parameters(),1.0)
            if not torch.isfinite(grad):
                raise ValueError("Nonfinite gradient")
            optimizer.step()
            updates += 1
            losses.append(float(loss.detach()))
        model.eval()
        metrics = evaluate(model,dev_rows,device)
        row = {"epoch":epoch,"updates":updates,"train_loss":sum(losses)/len(losses),"dev":metrics}
        history.append(row)
        epoch_path = save_epoch(epoch,updates)
        if metrics["log_loss"] < best:
            best,best_epoch = metrics["log_loss"],epoch
            import shutil
            shutil.copyfile(epoch_path,folder/"best.pt")
        write(folder/"history.json",history)
        print({"epoch":epoch,"updates":updates,"loss":round(row["train_loss"],4),"dev_brier":round(metrics["brier"],4)},flush=True)
    report = {"parameters":config["parameters"],"gradient_updates":updates,"best_epoch":best_epoch,
              "constant_dev":baseline,"untrained_dev":initial,"best_dev":history[best_epoch-1]["dev"],
              "seconds":time.perf_counter()-started,"checkpoint_sha256":sha(folder/"best.pt"),
              "epoch_checkpoints":{p.name:sha(p) for p in sorted(folder.glob("epoch-*.pt"))},
              "limitation":"Prefix prediction calibration is not proof of improved LLM generation; requires paired development rollouts."}
    write(folder/"report.json",report)
    print(report,flush=True)
    return report
