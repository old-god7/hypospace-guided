"""Check every packaged file against the final manifest using standard Python."""
from pathlib import Path
import hashlib
import json
root=Path(__file__).resolve().parent
manifest=json.loads((root/'PACKAGE_SHA256.json').read_text(encoding='utf-8'))
actual={p.relative_to(root).as_posix() for p in root.rglob('*') if p.is_file() and '__pycache__' not in p.parts and '.git' not in p.parts and p.name!='PACKAGE_SHA256.json'}
generated={'code/third_party/hypospace/causal/generate_causal_dataset.py', 'code/third_party/hypospace/causal/modules/models.py', 'code/vendor/constraint_sampling.py', 'code/third_party/hypospace/causal/run_causal_benchmark.py', 'code/checkpoints/gru-dev32-v2/epoch-005.pt'}
assert actual-set(manifest) <= generated and set(manifest) <= actual,'Package file set differs'
for rel,expected in manifest.items():
    assert hashlib.sha256((root/rel).read_bytes()).hexdigest()==expected,rel
print('PASS:',len(manifest),'file hashes')
