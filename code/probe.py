"""Small real-model interface witness, not a benchmark performance experiment."""
from hypoguide.client import LocalClient, options
from hypoguide.tasks import Causal, State
from hypoguide.util import ROOT, write, digest


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", default="probe")
    args = parser.parse_args()
    directory = ROOT / "runs" / args.run
    client = LocalClient("http://127.0.0.1:18387", directory / "requests")
    client.call("/health", key="health")
    public = {"id": "interface-witness", "domain": "causal", "size": 4, "observations": [[0, [1, 2]]]} 
    state = State(Causal(public))
    prompt = client.template(state.prompt(), "template")
    prefix, steps = "", []
    from hypoguide.vocab import causal_pieces
    vocab = causal_pieces()
    for i in range(32):
        allowed = [c for c in vocab if state.accepts_prefix(prefix+c["text"])]
        response = client.next(prompt + prefix, state.grammar(prefix), 430071+i, f"token-{i:03d}", allowed=allowed)
        choices = [c for c in options(response) if c["prob"] > 1e-12]
        for choice in choices:
            if not state.accepts_prefix(prefix + choice["text"]):
                raise ValueError("Returned support contains forbidden next token")
        emitted = response["content"]
        steps.append({"prefix": prefix, "choices": choices, "emitted": emitted})
        prefix += emitted
        if prefix.endswith('"') and len(prefix) > 1:
            break
    result = {"public": public, "output": prefix, "steps": steps, "inspection": state.observe(prefix),
              "probability_steps": len(steps), "kind": "real interface witness; no performance claim"}
    write(directory / "result.json", result)
    print({"output": prefix, "steps": len(steps), "status": result["inspection"]["status"],
           "max_support": max(len(s["choices"]) for s in steps)})


if __name__ == "__main__":
    main()
