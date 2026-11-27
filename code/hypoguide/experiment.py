"""Candidate budgets, crash-safe episodes, frozen provenance and raw scoring."""
import random
import math
import shutil
import time
from pathlib import Path
from statistics import mean

from .util import ROOT, read, write, digest, sha, source_hashes, resolve_data
from .tasks import Causal, State, Exhausted
from .client import LocalClient
from .decode import generate
from .model import load_predictor, context_text


def verify_data(split):
    manifest = read(ROOT / "data/manifest.json")
    if sha(ROOT / f"data/public/{split}.json") != manifest["splits"][split]["public_sha256"]:
        raise ValueError("Public data differs from manifest")
    return manifest


def run(name, split, budget=None, limit=None, strength=0.0, checkpoint=None, seed=430081,
        query_multiplier=None,
        proposal="llm", mode="step", epsilon=0.05, endpoint="http://127.0.0.1:18387"):
    if Path(name).name != name or not name or name in (".", ".."):
        raise ValueError("Run name must be a simple directory name")
    if budget is None and query_multiplier is None:
        budget = 32  # Small engineering pilot; formal evaluation can request --query-multiplier 2.
    if (budget is not None and (budget <= 0 or query_multiplier is not None)) or (query_multiplier is not None and query_multiplier <= 0):
        raise ValueError("Choose a positive fixed budget OR a positive reference-count multiplier")
    if strength < 0 or mode not in ("step", "native") or proposal not in ("llm", "uniform"):
        raise ValueError("Invalid experiment options")
    if split not in ("train", "dev", "test") or (split == "train" and (strength or mode != "step" or proposal != "llm")):
        raise ValueError("Training collection uses unguided Qwen step decoder")
    if mode == "native" and (strength or proposal != "llm"):
        raise ValueError("Native baseline is unguided Qwen only")
    if strength and not checkpoint:
        raise ValueError("Guided generation requires trained checkpoint")
    manifest = verify_data(split)
    checkpoint = Path(checkpoint).resolve() if checkpoint else None
    config = {"split": split, "budget": budget, "query_multiplier":query_multiplier,"limit": limit, "strength": strength,
              "checkpoint_sha256": sha(checkpoint) if checkpoint else None,
              "seed": seed, "proposal": proposal, "mode": mode, "epsilon": epsilon,
              "endpoint": endpoint, "data_sha256": digest(manifest),
              "source_hashes": source_hashes(), "temperature": 0.8, "top_p": 0.95,
              "sampler": "conditioned-logits-equal100bias-client-top_p-v1" if mode == "step" else "team-native-defaults"}
    if split == "test":
        frozen = read(ROOT / "freeze.json")
        if frozen["source_hashes"] != config["source_hashes"] or frozen["data_sha256"] != config["data_sha256"]:
            raise ValueError("Source/data differ from test freeze")
        if {k:config[k] for k in frozen["selected"]} not in frozen["allowed_variants"]:
            raise ValueError("Test variant not selected before freeze")
    directory = ROOT / "runs" / name
    directory.mkdir(parents=True, exist_ok=True)
    if (directory / "config.json").exists():
        if read(directory / "config.json") != config:
            raise ValueError("Run configuration or source changed; use a new run name")
    else:
        write(directory / "config.json", config)
        for relative in config["source_hashes"]:
            target = directory / "source" / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(ROOT / relative, target)
    if strength:
        import torch
        torch.set_num_threads(2)
    predictor = load_predictor(checkpoint)[0] if strength else None
    client = LocalClient(endpoint, directory / "requests")
    if proposal == "llm":
        props = client.call("/props", key="model-props")
        write(directory / "server_props.json", props)
    cases = read(ROOT / f"data/public/{split}.json")
    scheduled = {case["id"]:budget if budget is not None else math.ceil(query_multiplier * count)
                 for case,count in zip(cases,manifest["splits"][split]["reference_counts"])}
    if limit:
        cases = cases[:limit]
    stopped, started = False, time.perf_counter()
    for case in cases:
        case_budget = scheduled[case["id"]]  # Scheduler only; never put into model/predictor state.
        state = State(Causal(case))
        case_seed = (seed + int(digest(case)[0:8],16)) % (2**31)
        reason = "budget"
        for t in range(case_budget):
            path = directory / "episodes" / case["id"] / f"{t:05d}.json"
            if path.exists():
                record = read(path)
                if record["before"] != __import__("json").loads(__import__("json").dumps(state.snapshot())):
                    raise ValueError("Replay state mismatch")
                outcome = state.observe(record["generation"]["response"])
                if digest(outcome) != digest(record["outcome"]):
                    raise ValueError("Replay outcome mismatch")
                continue
            try:
                state.grammar()
            except Exhausted:
                reason = "grammar_exhausted"
                break
            before = state.snapshot()
            generation = {"response": "", "steps": [], "context": context_text(before)}
            error = None
            begin = time.perf_counter()
            key = f"{case['id']}-{t:05d}"
            try:
                if mode == "native":
                    native = client.call("/v1/chat/completions", {
                        "model":"qwen2.5-1.5b-instruct-q4_k_m", "messages":[{"role":"user","content":state.prompt()}],
                        "temperature":0.8,"top_p":0.95,"max_tokens":32,"seed":case_seed+t,"grammar":state.grammar()},key+"-native")
                    generation["response"] = native["choices"][0]["message"]["content"] or ""
                else:
                    generation = generate(state,client,key,case_seed+t,predictor,strength,epsilon,proposal=proposal)
            except Exception as exc:
                # Failed/incomplete candidate consumes a slot, remains visible, no retry.
                error = f"{type(exc).__name__}: {exc}"
                stopped = True
            outcome = state.observe(generation["response"])
            if error is None and not outcome["grammar_obeyed"]:
                error, stopped = "Server/decoder violated grammar", True
            write(path, {"case": case, "index":t,"before":before,"generation":generation,
                         "outcome":outcome,"error":error,"seconds":time.perf_counter()-begin})
            if stopped:
                reason = "interrupted_error"
                break
        write(directory / "episodes" / case["id"] / "end.json", {
            "attempted":len(state.records),"valid":sum(x["valid"] for x in state.records),
            "distinct_valid":len(state.valid),"reason":reason,"allowed_budget":case_budget})
        print(f"{name} {case['id']} valid={sum(x['valid'] for x in state.records)}/{len(state.records)} new={len(state.valid)} {reason}",flush=True)
        if stopped:
            break
    write(directory / "state.json", {"complete":not stopped,"seconds_this_invocation":time.perf_counter()-started,
                                       "kind":"training collection" if split == "train" else "development" if split == "dev" else "frozen test"})
    score(directory)
    if stopped:
        raise RuntimeError("Run retained failure slot and stopped for inspection; no automatic retries")


def score(directory):
    from .official import Official
    directory = Path(directory)
    config = read(directory / "config.json")
    split = config["split"]
    data_directory,manifest = resolve_data(config["data_sha256"])
    if sha(data_directory / f"evaluator/{split}.json") != manifest["splits"][split]["evaluator_sha256"]:
        raise ValueError("Evaluator data changed")
    gold = {r["id"]:r for r in read(data_directory / f"evaluator/{split}.json")}
    cases = read(data_directory / f"public/{split}.json")
    if config["limit"]:
        cases = cases[:config["limit"]]
    rows = []
    for case in cases:
        folder = directory / "episodes" / case["id"]
        if not (folder / "end.json").exists():
            continue
        state = State(Causal(case))
        official = Official(state.task)
        seen, found, curve = set(), set(), []
        nvalid = 0
        records = sorted(folder.glob("[0-9]*.json"))
        for i,path in enumerate(records):
            r = read(path)
            if digest(r["before"]) != digest(state.snapshot()):
                raise ValueError("Scoring state replay differs")
            outcome = state.observe(r["generation"]["response"])
            if digest(outcome) != digest(r["outcome"]):
                raise ValueError("Scoring outcome replay differs")
            parsed, valid, key = official.inspect(outcome["value"])
            if valid != outcome["valid"]:
                raise ValueError("Team/official validity disagree")
            if parsed:
                seen.add(key)
            if valid:
                nvalid += 1
                if outcome["value"] not in gold[case["id"]]["solutions"]:
                    raise ValueError("Valid candidate absent from reference set")
                found.add(key)
            curve.append({"attempts":i+1,"distinct_valid":len(found),"recovery":len(found)/gold[case["id"]]["reference_count"]})
        n = len(records)
        if n:
            rows.append({"id":case["id"],"attempts":n,"allowed":read(folder/"end.json")["allowed_budget"],
                         "validity":nvalid/n,"uniqueness":len(seen)/n,"recovery":curve[-1]["recovery"],
                         "distinct_valid":len(found),"reference_count":gold[case["id"]]["reference_count"],
                         "errors":sum(bool(read(p)["error"]) for p in records),"curve":curve})
    requests = [read(p) for p in (directory / "requests").glob("*.json")]
    completions = [r for r in requests if r["path"] in ("/completion","/v1/chat/completions")]
    token_forward = sum(r.get("response",{}).get("timings",{}).get("predicted_n",
                        r.get("response",{}).get("usage",{}).get("completion_tokens",0)) for r in completions)
    prompt_evaluated = sum(r.get("response",{}).get("timings",{}).get("prompt_n",0) for r in completions)
    native_prompt_usage = sum(r.get("response",{}).get("usage",{}).get("prompt_tokens",0)
                              for r in completions if r["path"] == "/v1/chat/completions")
    summary = {"kind":read(directory/"state.json")["kind"],"complete":read(directory/"state.json")["complete"],
               "scope":"Causal only; compact encoding, no retries, actual-attempt V/U denominators; not full official runner replication",
               "config_sha256":digest(config),"cases":len(rows),"episodes":rows,
               "metrics":{m:mean(r[m] for r in rows) if rows else None for m in ("validity","uniqueness","recovery","distinct_valid")},
               "cost":{"candidate_slots":sum(r["attempts"] for r in rows),"http_requests":len(requests),
                       "completion_http_requests":len(completions),"failed_requests":sum(r["status"]!="ok" for r in requests),
                       "actual_model_predicted_tokens":token_forward,"actual_model_prompt_evaluated_tokens":prompt_evaluated,
                       "native_logical_prompt_tokens":native_prompt_usage,
                       "completion_request_seconds":sum(r.get("seconds",0) for r in completions),"paid_api_calls":0}}
    write(directory / "summary.json",summary)
    print({"run":directory.name,"metrics":summary["metrics"],"cost":summary["cost"]},flush=True)
    return summary
