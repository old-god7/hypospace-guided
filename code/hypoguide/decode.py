import math
import random
import time
from .client import options
from .model import context_text
from .vocab import causal_pieces


def distribution(choices, values=None, strength=0.0, epsilon=0.05, top_p=0.95):
    if strength < 0 or epsilon <= 0 or not 0 < top_p <= 1:
        raise ValueError("Invalid guidance configuration")
    if not choices or any(not math.isfinite(c["prob"]) or c["prob"] <= 0 for c in choices):
        raise ValueError("Invalid base probabilities")
    # Apply the common top-p BEFORE guidance, identically for lambda=0 and guided.
    order = sorted(range(len(choices)), key=lambda i: -choices[i]["prob"])
    keep, mass = [], 0.0
    for i in order:
        keep.append(i)
        mass += choices[i]["prob"]
        if mass >= top_p:
            break
    if strength and (values is None or len(values) != len(choices) or
                     any(not math.isfinite(v) or not 0 <= v <= 1 for v in values)):
        raise ValueError("Missing or invalid learned predictions")
    logs = [math.log(choices[i]["prob"]) + (strength * math.log(epsilon+values[i]) if strength else 0.0) for i in keep]
    peak = max(logs)
    weights = [math.exp(v-peak) for v in logs]
    total = sum(weights)
    result = [0.0] * len(choices)
    for i, w in zip(keep, weights):
        result[i] = w / total
    return result


def draw(probabilities, rng):
    point = rng.random()
    for i, p in enumerate(probabilities):
        point -= p
        if point <= 0:
            return i
    return len(probabilities)-1


def conditioned_options(response, allowed):
    reported = options(response)
    mapping = {c["id"]: c["text"] for c in allowed}
    leakage = sum(c["prob"] for c in reported if c["id"] not in mapping)
    if leakage > 1e-6:
        raise ValueError(f"Grammar probability leakage {leakage}; cannot use as conditioned logits")
    selected = []
    for c in reported:
        if c["id"] in mapping:
            if c["text"] != mapping[c["id"]]:
                raise ValueError("GGUF/native token surface mismatch")
            selected.append(c)
    if {c["id"] for c in selected} != set(mapping):
        raise ValueError("Missing allowed token probability; refusing silent truncation")
    mass = sum(c["prob"] for c in selected)
    for c in selected:
        c["prob"] /= mass
    return selected, leakage


def generate(state, client, key, seed, predictor=None, strength=0.0, epsilon=0.05, top_p=0.95, proposal="llm"):
    state.grammar()  # Empty-language check BEFORE any model call.
    context = context_text(state.snapshot())
    prompt = client.template(state.prompt(), key+"-template") if proposal == "llm" else None
    rng = random.Random(seed)
    prefix, steps = "", []
    vocab = causal_pieces() if proposal == "llm" else [{"id": -i-1, "text": c} for i,c in enumerate(['"', '0', '1'])]
    for index in range(64):
        allowed = [c for c in vocab if state.accepts_prefix(prefix+c["text"])]
        if not allowed:
            raise ValueError("Grammar supports suffix but vocabulary has no continuation")
        response, leakage = None, 0.0
        if proposal == "llm":
            response = client.next(prompt+prefix, state.grammar(prefix), seed+index,
                                   f"{key}-token-{index:03d}", allowed=allowed)
            choices, leakage = conditioned_options(response, allowed)
        else:
            # Exact uniform completed encodings under the team's CURRENT grammar,
            # not a weak uniform-next-bit substitute. Counts are not gold DAG counts.
            counts = [state.completion_count(prefix+c["text"]) for c in allowed]
            choices = [{**c, "prob": n/sum(counts)} for c,n in zip(allowed,counts)]
        started = time.perf_counter()
        # lambda=0 does not read or execute a learned module.
        values = predictor.predict(context, [prefix+c["text"] for c in choices]) if strength else None
        probabilities = distribution(choices, values, strength, epsilon, top_p if proposal == "llm" else 1.0)
        chosen = draw(probabilities, rng)
        text = choices[chosen]["text"]
        steps.append({"prefix": prefix, "choices": choices, "values": values,
                      "q": probabilities, "selected": chosen, "text": text,
                      "guidance_seconds": time.perf_counter()-started, "probability_leakage": leakage})
        prefix += text
        if len(prefix) > 1 and prefix.endswith('"'):
            return {"response": prefix, "steps": steps, "context": context}
    raise ValueError("Maximum decoding steps exhausted")
