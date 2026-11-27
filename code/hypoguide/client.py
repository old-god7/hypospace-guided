"""Loopback-only native llama.cpp client with durable, no-retry request journal."""
import json
import time
from pathlib import Path
from urllib.parse import urlparse
from urllib.request import Request, build_opener, ProxyHandler

from .util import write, digest


class LocalClient:
    def __init__(self, url, journal):
        parsed = urlparse(url)
        if parsed.scheme != "http" or parsed.hostname not in {"127.0.0.1", "localhost", "::1"} or parsed.username or parsed.password:
            raise ValueError("Only local unpaid HTTP inference is supported")
        self.url = url.rstrip("/")
        self.journal = Path(journal)
        self.journal.mkdir(parents=True, exist_ok=True)
        self.opener = build_opener(ProxyHandler({}))
        self.counter = 0

    def call(self, path, body=None, key=None):
        if key is None:
            key = f"meta-{time.time_ns()}"
        filename = self.journal / f"{key}.json"
        identity = digest({"url": self.url, "path": path, "body": body})
        if filename.exists():
            from .util import read
            previous = read(filename)
            if previous["identity"] != identity:
                raise ValueError("Request identity changed on resume")
            if previous["status"] != "ok":
                raise RuntimeError("Failed or interrupted request retained; never automatically resent")
            return previous["response"]
        record = {"identity": identity, "path": path, "body": body, "status": "pending", "started_ns": time.time_ns()}
        write(filename, record)
        started = time.perf_counter()
        try:
            req = Request(self.url + path, json.dumps(body).encode() if body is not None else None,
                          {"Content-Type": "application/json"})
            with self.opener.open(req, timeout=90) as response:
                result = json.load(response)
            record.update(status="ok", response=result)
        except Exception as exc:
            record.update(status="error", error=f"{type(exc).__name__}: {exc}")
            raise
        finally:
            record["seconds"] = time.perf_counter() - started
            write(filename, record)
        return result

    def template(self, message, key):
        return self.call("/apply-template", {"messages": [{"role": "user", "content": message}],
                                            "add_generation_prompt": True}, key)["prompt"]

    def next(self, prompt, grammar, seed, key, temperature=0.8, top_p=0.95, n_probs=256, allowed=None):
        body = {"prompt": prompt, "grammar": grammar, "seed": seed,
                "n_predict": 1, "n_probs": n_probs, "post_sampling_probs": True,
                "return_tokens": True, "cache_prompt": True, "id_slot": 0,
                "temperature": temperature, "top_p": top_p, "top_k": 40, "min_p": 0.05,
                "repeat_penalty": 1.0, "stream": False}
        if allowed is not None:
            if not allowed:
                raise ValueError("No allowed vocabulary token")
            # Equal additive bias preserves relative LLM logits among admissible
            # tokens and makes lazy-grammar probability leakage negligible.
            # Apply sampling filters to the conditioned probabilities on client.
            body.update(logit_bias=[[c["id"], 100.0] for c in allowed],
                        top_k=0, top_p=1.0, min_p=0.0, n_probs=max(32, len(allowed)+1))
        return self.call("/completion", body, key)


def options(response):
    rows = response.get("probs", response.get("completion_probabilities", []))
    if len(rows) != 1:
        raise ValueError("Expected exactly one probability step")
    choices = rows[0].get("top_probs")
    if choices is None:
        raise ValueError("Server did not return post-sampling probabilities")
    result = []
    for choice in choices:
        probability = choice["prob"]
        if probability <= 0:
            continue
        text = bytes(choice["bytes"]).decode("utf-8", errors="strict") if "bytes" in choice else choice["token"]
        result.append({"id": choice["id"], "text": text, "prob": probability})
    mass = sum(c["prob"] for c in result)
    if not result or abs(mass - 1.0) > 2e-4:
        raise ValueError(f"Incomplete probability support: mass={mass}; increase n_probs")
    for choice in result:
        choice["prob"] /= mass
    return result
