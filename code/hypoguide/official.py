"""Pinned official parser/validator, loaded without provider/API CLI imports."""
import ast
from functools import lru_cache
import sys
import types
from .util import ROOT, sha

COMMIT = "c69e9318577b34b5b896996571aefd4ba6053f58"
EXPECTED = {"causal/modules/models.py": "9264174d61ece6147133f7657796e86510366dc550ea40b323ce01e665244820",
            "causal/generate_causal_dataset.py": "7cd9a42ceb41b9c76ae5eda41eac53bd96542d06ee27808823133571ce38d817",
            "causal/run_causal_benchmark.py": "65bc7d0bdb377b295c9992cf20fc55b1357214b5e6717c3852c110be4bdb6625"}


def definitions(relative, inject=None):
    path = ROOT / "third_party/hypospace" / relative
    if sha(path) != EXPECTED[relative]:
        raise ValueError("Official source hash mismatch")
    name = "hypoguide_official_" + relative.replace("/", "_").replace(".", "_")
    module = types.ModuleType(name)
    sys.modules[name] = module
    module.__dict__.update(inject or {})
    module.LLMInterface = object
    nodes = []
    for node in ast.parse(path.read_text(encoding="utf-8")).body:
        if isinstance(node, ast.ImportFrom) and ((node.module or "").startswith("modules") or node.module == "generate_causal_dataset"):
            continue
        if isinstance(node, (ast.Import, ast.ImportFrom, ast.Assign, ast.FunctionDef, ast.ClassDef)):
            nodes.append(node)
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(path), "exec"), module.__dict__)
    return module


@lru_cache(maxsize=1)
def modules():
    models = definitions("causal/modules/models.py")
    data = definitions("causal/generate_causal_dataset.py", {"CausalGraph": models.CausalGraph})
    runner = definitions("causal/run_causal_benchmark.py", {"CausalGraph": models.CausalGraph, "CausalDatasetGenerator": data.CausalDatasetGenerator})
    return models, runner


class Official:
    def __init__(self, task):
        _, runner = modules()
        self.benchmark = runner.CausalBenchmarkEnhanced.__new__(runner.CausalBenchmarkEnhanced)
        self.benchmark.nodes = list("ABCDE"[:task.graph.size])
        self.benchmark.max_edges = None
        self.observations = [{"perturbed_node": self.benchmark.nodes[s],
                              "effects": {n: int(i in affected) for i,n in enumerate(self.benchmark.nodes)}}
                             for s, affected in task.graph.observations]
        self.task = task

    def inspect(self, value):
        if value is None:
            return False, False, None
        labels = self.benchmark.nodes
        edges = [f"{labels[u]}->{labels[v]}" for (u,v),bit in zip(self.task.graph.edges,value) if bit == "1"]
        text = "Graph: " + (", ".join(edges) if edges else "(none)")
        graph = self.benchmark.parse_llm_response(text)
        if graph is None:
            return False, False, None
        return True, bool(self.benchmark.validate_hypothesis(graph,self.observations)), graph.get_hash()
