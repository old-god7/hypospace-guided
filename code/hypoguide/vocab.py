"""Read only GGUF metadata; never load/modify model tensors."""
import re
import struct
from .util import ROOT, read, sha, write


def pieces_from_gguf(path):
    with open(path, "rb") as f:
        def unpack(fmt):
            n = struct.calcsize(fmt)
            return struct.unpack(fmt, f.read(n))[0]

        def string():
            return f.read(unpack("<Q")).decode("utf-8")

        formats = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f", 7: "<?", 10: "<Q", 11: "<q", 12: "<d"}

        def value(kind, keep=False):
            if kind == 8:
                return string()
            if kind == 9:
                element, count = unpack("<I"), unpack("<Q")
                if not keep and element in formats:
                    f.seek(struct.calcsize(formats[element]) * count, 1)
                    return None
                values = [value(element) for _ in range(count)]
                return values if keep else None
            if kind not in formats:
                raise ValueError(f"Unknown GGUF metadata type {kind}")
            return unpack(formats[kind])

        if f.read(4) != b"GGUF" or unpack("<I") not in (2, 3):
            raise ValueError("Unsupported GGUF")
        unpack("<Q")
        count = unpack("<Q")
        for _ in range(count):
            key, kind = string(), unpack("<I")
            item = value(kind, key == "tokenizer.ggml.tokens")
            if key == "tokenizer.ggml.tokens":
                # ASCII bit/quote strings have identical byte-BPE surface forms.
                return [{"id": i, "text": token} for i, token in enumerate(item)
                        if re.fullmatch('[01"]+', token)]
    raise ValueError("Tokenizer vocabulary missing")


def causal_pieces():
    path = ROOT / "runtime.local.json"
    if not path.exists():
        from pathlib import Path
        receipt = ROOT / "runs/server.json"
        if receipt.exists():
            command = read(receipt)["command"]
            model = Path(command[command.index("--model")+1])
        else:
            model = ROOT.parent / "HypoSpace_Constraints/runtime/qwen2.5-1.5b-instruct-q4_k_m.gguf"
        if sha(model) != "6a1a2eb6d15622bf3c96857206351ba97e1af16c30d7a74ee38970e434e9407e":
            raise ValueError("Unverified Qwen GGUF")
        pieces = pieces_from_gguf(model)
        write(path, {"model_sha256": sha(model), "causal_pieces": pieces})
    return read(path)["causal_pieces"]
