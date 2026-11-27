from pathlib import Path
import hashlib
import json
import os
import sys
import importlib.util

ROOT = Path(__file__).resolve().parents[1]


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as out:
        json.dump(obj, out, ensure_ascii=False, indent=2, allow_nan=False)
        out.flush()
        os.fsync(out.fileno())
    tmp.replace(path)


def digest(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()).hexdigest()


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as inp:
        for block in iter(lambda: inp.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def source_hashes():
    paths = [*ROOT.glob("*.py"), *(ROOT / "hypoguide").glob("*.py"), *(ROOT / "vendor").glob("*.py")]
    return {p.relative_to(ROOT).as_posix(): sha(p) for p in sorted(paths)}


def resolve_data(expected=None):
    """Old runs keep their original data version after a prospective split repair."""
    candidates = [ROOT / "data", *sorted((ROOT / "data/archive").glob("*"))]
    for directory in candidates:
        if (directory / "manifest.json").exists():
            manifest = read(directory / "manifest.json")
            if expected is None or digest(manifest) == expected:
                return directory, manifest
    raise ValueError("Matching versioned data manifest unavailable")


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def team():
    name = "hypoguide_team_pinned"
    if name not in sys.modules:
        path = ROOT / "vendor/constraint_sampling.py"
        expected = read(ROOT / "vendor/source.json")["files_sha256"]["constraint_sampling.py"]
        if sha(path) != expected:
            raise ValueError("Team source hash mismatch")
        load_module(name, path)
    return sys.modules[name]
