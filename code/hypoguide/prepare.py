"""Evaluator-only preparation; never imported by the decoder or predictor."""
from collections import defaultdict
from itertools import combinations, permutations
from functools import lru_cache
import shutil
import random
import time

from .util import ROOT, read, write, digest, sha
from .tasks import Causal


def canonical_observations(size, observations):
    return min(tuple(sorted((p[s], tuple(sorted(p[v] for v in effects))) for s, effects in observations))
               for p in permutations(range(size)))


@lru_cache(maxsize=2)
def edge_permutations(size):
    edges = [(u,v) for u in range(size) for v in range(size) if u != v]
    index = {e:i for i,e in enumerate(edges)}
    return tuple(tuple(index[(p[u],p[v])] for u,v in edges) for p in permutations(range(size)))


def canonical_support(size, solutions):
    """Evaluator-only equivalence, including redundant/different observations."""
    selected = [[i for i,b in enumerate(value) if b == "1"] for value in solutions]
    return min(digest(sorted(sum(1 << mapping[i] for i in ones) for ones in selected))
               for mapping in edge_permutations(size))


def universe(size):
    edges = tuple((u, v) for u in range(size) for v in range(size) if u != v)
    index = {edge: i for i, edge in enumerate(edges)}
    values = set()
    for order in permutations(range(size)):
        forward = [index[(order[i], order[j])] for i in range(size) for j in range(i+1, size)]
        for mask in range(1 << len(forward)):
            bits = ["0"] * len(edges)
            for k, position in enumerate(forward):
                if mask >> k & 1:
                    bits[position] = "1"
            values.add("".join(bits))
    if len(values) != {4: 543, 5: 29281}[size]:
        raise ValueError("DAG enumeration mismatch")
    result = []
    for bits in sorted(values):
        adjacency = [[] for _ in range(size)]
        for (u, v), symbol in zip(edges, bits):
            if symbol == "1":
                adjacency[u].append(v)
        effects = []
        for source in range(size):
            reached = {source}
            pending = [source]
            while pending:
                for target in adjacency[pending.pop()]:
                    if target not in reached:
                        reached.add(target)
                        pending.append(target)
            effects.append(tuple(sorted(reached - {source})))
        result.append((bits, effects))
    return result


def prepare(train=12, dev=4, test=8, seed=430079, upgrade=False):
    manifest_path = ROOT / "data/manifest.json"
    settings = {"train": train, "dev": dev, "test": test, "seed": seed,
                "size": 5, "interventions": [2, 3, 4], "min_reference": 16, "max_reference": 1200}
    if manifest_path.exists():
        previous = read(manifest_path)
        if previous.get("schema_version", 1) < 2:
            if not upgrade:
                raise ValueError("Pilot v1 needs support-isomorphism repair. Use prepare --upgrade; old files will be archived.")
            # These are this project's generated files, not moved/deleted assets.
            # Retain the EXACT manifest and both old splits for all old run hashes.
            archived = ROOT / "data/archive/pilot-v1"
            if archived.exists():
                raise ValueError("Pilot archive already exists; inspect before another upgrade")
            for relative in ["manifest.json", *[f"{kind}/{split}.json" for kind in ("public","evaluator") for split in ("train","dev","test")]]:
                target = archived / relative
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(ROOT / "data" / relative, target)
        else:
            if previous["settings"] != settings:
                raise ValueError("Prepared data already fixed; use separate project version for a new split")
            for split, files in previous["splits"].items():
                for kind in ("public", "evaluator"):
                    if sha(ROOT / f"data/{kind}/{split}.json") != files[f"{kind}_sha256"]:
                        raise ValueError("Prepared data hash differs")
            print("Retained existing split", flush=True)
            return previous
    started = time.perf_counter()
    size = settings["size"]
    dags = universe(size)
    groups = defaultdict(list)
    for bits, effects in dags:
        for k in settings["interventions"]:
            for sources in combinations(range(size), k):
                groups[tuple((s, effects[s]) for s in sources)].append(bits)
    excluded, excluded_support = set(), set()
    prior_paths = sorted((ROOT.parent / "HypoSpace_Constraints/data/public").glob("*.json"))
    for path in prior_paths:
        for row in read(path):
            if row["size"] == size:
                excluded.add(canonical_observations(size, row["observations"]))
    for path in (ROOT.parent / "HypoSpace_Constraints/data/evaluator").glob("*.json"):
        for row in read(path):
            if row["size"] == size:
                excluded_support.add(canonical_support(size,row["solutions"]))
    old = ROOT.parent / ".project_review/eec4300-hypospace/results/constraint-qwen.jsonl"
    if old.exists():
        import json
        for line in old.read_text(encoding="utf-8").splitlines()[1:]:
            task = json.loads(line)["instance"]["task"]
            if task.get("size") == size:
                excluded.add(canonical_observations(size, task["observations"]))
                solutions = [v for v,effects in dags if all(tuple(effects[s]) == tuple(targets) for s,targets in task["observations"])]
                excluded_support.add(canonical_support(size,solutions))
    classes = defaultdict(list)
    for observations, solutions in sorted(groups.items()):
        if settings["min_reference"] <= len(solutions) <= settings["max_reference"]:
            key = canonical_observations(size, observations)
            if key not in excluded:
                classes[key].append((observations, solutions))
    if len(classes) < train + dev + test:
        raise ValueError(f"Only {len(classes)} fresh isomorphism classes, need {train+dev+test}")
    rng = random.Random(seed)
    keys = sorted(classes)
    rng.shuffle(keys)
    cursor, supports, support_classes, splits = 0, set(), set(), {}
    for split, count in (("train", train), ("dev", dev), ("test", test)):
        public, evaluator, isomorphism, support_isomorphism = [], [], [], []
        while len(public) < count:
            if cursor == len(keys):
                raise ValueError("Insufficient groups after support deduplication")
            key = keys[cursor]
            cursor += 1
            observations, solutions = rng.choice(classes[key])
            support = digest(solutions)
            support_class = canonical_support(size,solutions)
            if support in supports or support_class in support_classes or support_class in excluded_support:
                continue
            supports.add(support)
            support_classes.add(support_class)
            row = {"id": "causal5_" + digest(observations)[:12], "domain": "causal",
                   "size": size, "observations": observations}
            Causal(row)
            public.append(row)
            evaluator.append({"id": row["id"], "reference_count": len(solutions),
                              "solutions": solutions, "support_sha256": support})
            isomorphism.append(digest(key))
            support_isomorphism.append(support_class)
        for kind, rows in (("public", public), ("evaluator", evaluator)):
            write(ROOT / f"data/{kind}/{split}.json", rows)
        splits[split] = {"cases": count, "isomorphism_groups": isomorphism,
                         "support_isomorphism_groups": support_isomorphism,
                         "reference_counts": [r["reference_count"] for r in evaluator],
                         "public_sha256": sha(ROOT / f"data/public/{split}.json"),
                         "evaluator_sha256": sha(ROOT / f"data/evaluator/{split}.json")}
    manifest = {"schema_version":2,"settings": settings, "splits": splits, "universe_dags": len(dags),
                "eligible_isomorphism_classes": len(classes), "excluded_prior_classes": len(excluded),
                "prior_sources": {p.name: sha(p) for p in prior_paths},
                "excluded_prior_support_isomorphism_classes":len(excluded_support),
                "scope": "Five nodes, 2/3/4 interventions; observation AND solution-support node-renaming isomorphism-disjoint between splits and prior local cases. Not the previous two-intervention test distribution.",
                "preparation_seconds": time.perf_counter()-started}
    write(manifest_path, manifest)
    print({"classes": len(classes), "splits": {s: x["cases"] for s,x in splits.items()},
           "seconds": round(manifest["preparation_seconds"], 2)}, flush=True)
    return manifest
