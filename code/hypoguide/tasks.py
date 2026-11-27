"""Only public observations enter the online state. No reference enumeration."""
from typing import Protocol
import json
from functools import lru_cache

from .util import team, digest

TEAM = team()


class Task(Protocol):
    """Extension seam for later voxel/Boolean adapters; not implemented claims."""
    domain: str

    def prompt(self) -> str: ...
    def inspect(self, value): ...
    def key(self, value): ...
    def parse(self, response): ...


class Exhausted(ValueError):
    pass


class Causal:
    domain = "causal"

    def __init__(self, public):
        if set(public) != {"id", "domain", "size", "observations"} or public["domain"] != self.domain:
            raise ValueError("Only id/domain/size/observations accepted; reference fields forbidden")
        self.public = public
        self.graph = TEAM.GraphTask(public["size"], tuple((s, tuple(v)) for s, v in public["observations"]))
        self.domains = self.graph.allowed()

    def prompt(self):
        return self.graph.describe()

    def inspect(self, value):
        return self.graph.inspect(value)

    def parse(self, response):
        return TEAM.parse_encoding(response, self.graph.domains)

    def key(self, value):
        return value  # Exact labeled edge set; official check is done separately.


class State:
    def __init__(self, task):
        self.task = task
        self.domains = task.domains
        self.patterns, self.valid, self.records = [], [], []

    def prompt(self):
        prompt = self.task.prompt()
        if self.valid:
            prompt += "\nTry a different answer from: " + ", ".join(map(json.dumps, self.valid[-12:])) + "."
        return prompt

    def snapshot(self):
        # All online constraints, bounded prompt history, and public statistics.
        snapshot = {"domain": self.task.domain, "public": self.task.public,
                "domains": self.domains, "patterns": self.patterns,
                "recent_valid": self.valid[-12:], "valid_count": len(self.valid),
                "attempts": len(self.records),
                "failures": sum(not r["valid"] for r in self.records)}
        return json.loads(json.dumps(snapshot))  # Detach from future add_pattern mutations.

    def grammar(self, prefix=""):
        """Derivative of the SAME team grammar after generated prefix.

        This only reasons about existing clauses, never graph semantics or gold.
        Native one-token calls restart the grammar, so it must describe the suffix.
        """
        if prefix == "":
            try:
                return TEAM.compile_grammar(self.domains, self.patterns)
            except ValueError as exc:
                if str(exc) == "No admissible encoding remains under the generation constraints.":
                    raise Exhausted(str(exc)) from exc
                raise
        if not prefix.startswith('"') or '"' in prefix[1:]:
            raise ValueError("Invalid partial encoding")
        bits = prefix[1:]
        if len(bits) > len(self.domains) or any(c not in d for c, d in zip(bits, self.domains)):
            raise ValueError("Prefix violates domains")
        active = []
        for pattern in self.patterns:
            if any(i < len(bits) and bits[i] != c for i, c in pattern):
                continue
            rest = tuple((i-len(bits), c) for i, c in pattern if i >= len(bits))
            if not rest:
                raise ValueError("Prefix violates excluded pattern")
            active.append(rest)
        if len(bits) == len(self.domains):
            return 'root ::= "\\\""\n'
        try:
            grammar = TEAM.compile_grammar(self.domains[len(bits):], active)
        except ValueError as exc:
            raise ValueError("Prefix has no grammar completion") from exc
        lines = grammar.splitlines()
        # Team root ::= opening-quote sN closing-quote; opening quote already emitted.
        first = lines[0].split()[3]
        lines[0] = f'root ::= {first} "\\\""'
        return "\n".join(lines) + "\n"

    def accepts_prefix(self, text):
        if text.endswith('"') and len(text) > 1:
            value = self.task.parse(text)
            return value is not None and self.obeys(value)
        try:
            self.grammar(text)
            return True
        except ValueError:
            return False

    def obeys(self, value):
        return (all(c in d for c, d in zip(value, self.domains)) and
                not any(all(value[i] == c for i, c in p) for p in self.patterns))

    def completion_count(self, prefix):
        if prefix.endswith('"') and len(prefix) > 1:
            return int(self.accepts_prefix(prefix))
        grammar = self.grammar(prefix)
        lines = grammar.splitlines()
        counts = {}
        for line in lines[1:]:
            name, body = line.split(" ::= ")
            counts[name] = sum(counts[option.split()[1]] if len(option.split()) > 1 else 1 for option in body.split(" | "))
        references = [part for part in lines[0].split()[2:] if part in counts]
        return counts[references[0]] if references else 1

    def observe(self, response):
        value = self.task.parse(response)
        status, certificate = self.task.inspect(value) if value is not None else ("format", ())
        new = status == "valid" and value not in self.valid
        obeyed = value is not None and self.obeys(value)
        blocked = certificate if status != "valid" else TEAM.full_pattern(value)
        if blocked:
            TEAM.add_pattern(self.patterns, blocked)
        if new:
            self.valid.append(value)
        row = {"value": value, "status": status, "valid": status == "valid",
               "new_valid": bool(new), "grammar_obeyed": obeyed, "blocked": blocked}
        self.records.append(row)
        return row


def encode_context(snapshot):
    """Same byte serialization for training and inference; no answer/count fields."""
    public = snapshot["public"]
    Causal(public)  # Fail closed against accidental reference fields.
    return json.dumps(snapshot, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
