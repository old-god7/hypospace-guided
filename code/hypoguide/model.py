"""A small byte-GRU success predictor; not another language model."""
import json
import torch
from torch import nn
from torch.nn.utils.rnn import pad_sequence, pack_padded_sequence

from .tasks import encode_context

ARCH = {"embedding": 32, "hidden": 96, "head": 64, "max_context_bytes": 512,
        "serialization": "public-summary-last32clauses-last6valid-first256-last256-v1"}


def context_text(snapshot):
    encode_context(snapshot)  # Validate the public-only boundary first.
    public = {k: v for k, v in snapshot["public"].items() if k != "id"}
    obj = {"public": public, "domains": snapshot["domains"],
           "attempts": snapshot["attempts"], "valid_count": snapshot["valid_count"],
           "failures": snapshot["failures"], "pattern_count": len(snapshot["patterns"]),
           "patterns": snapshot["patterns"][-32:], "recent_valid": snapshot["recent_valid"][-6:]}
    return json.dumps(obj, separators=(",", ":"), ensure_ascii=True)


def ids(context, prefix, max_bytes=512):
    raw = context.encode("utf-8")
    if len(raw) > max_bytes:
        half = max_bytes // 2
        raw = raw[:half] + b"~" + raw[-half:]
    return torch.tensor([257] + [b+1 for b in raw] + [258] + [b+1 for b in prefix.encode("utf-8")], dtype=torch.long)


def batch(rows, device):
    sequences = [ids(context, prefix) for context, prefix in rows]
    lengths = torch.tensor([len(x) for x in sequences], dtype=torch.long)
    return pad_sequence(sequences, batch_first=True).to(device), lengths


class Predictor(nn.Module):
    def __init__(self, architecture=None):
        super().__init__()
        self.architecture = architecture or ARCH.copy()
        a = self.architecture
        self.embedding = nn.Embedding(259, a["embedding"], padding_idx=0)
        self.gru = nn.GRU(a["embedding"], a["hidden"], batch_first=True)
        self.head = nn.Sequential(nn.Linear(a["hidden"], a["head"]), nn.ReLU(), nn.Linear(a["head"], 1))

    def forward(self, tokens, lengths):
        embedded = self.embedding(tokens)
        packed = pack_padded_sequence(embedded, lengths.cpu(), batch_first=True, enforce_sorted=False)
        _, hidden = self.gru(packed)
        return self.head(hidden[-1]).squeeze(-1)

    @torch.inference_mode()
    def predict(self, context, prefixes):
        self.eval()
        device = next(self.parameters()).device
        cache = getattr(self, "_context_cache", None)
        if cache is None or cache[0] != context:
            tokens = ids(context, "").unsqueeze(0).to(device)
            _, hidden = self.gru(self.embedding(tokens))
            self._context_cache = (context, hidden)
        hidden = self._context_cache[1].expand(-1,len(prefixes),-1).contiguous()
        sequences = [torch.tensor([b+1 for b in p.encode("utf-8")],dtype=torch.long) for p in prefixes]
        if any(len(p)==0 for p in sequences):
            return torch.sigmoid(self(*batch([(context,p) for p in prefixes],device))).cpu().tolist()
        tokens = pad_sequence(sequences,batch_first=True).to(device)
        lengths = torch.tensor([len(p) for p in sequences])
        packed = pack_padded_sequence(self.embedding(tokens),lengths,batch_first=True,enforce_sorted=False)
        _, hidden = self.gru(packed,hidden)
        return torch.sigmoid(self.head(hidden[-1]).squeeze(-1)).cpu().tolist()


def load_predictor(path, device="cpu"):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    model = Predictor(checkpoint["architecture"])
    model.load_state_dict(checkpoint["model"])
    model.to(device).eval()
    return model, checkpoint
