"""Stage hash-pinned small source dependencies; no model downloads or paid API."""
import argparse
from pathlib import Path
import shutil
from urllib.request import urlopen

from hypoguide.util import ROOT, sha, write

TEAM_COMMIT='c8530adfbf7d3cdb682f2a2cd3de61c2ddd18f0e'
TEAM_SHA='de40f87d33ad5d37bfb781f1d3dc9ccf61f26a43256e38546aa252f8108af5e9'
OFFICIAL_COMMIT='c69e9318577b34b5b896996571aefd4ba6053f58'
OFFICIAL={
    'causal/modules/models.py':'9264174d61ece6147133f7657796e86510366dc550ea40b323ce01e665244820',
    'causal/generate_causal_dataset.py':'7cd9a42ceb41b9c76ae5eda41eac53bd96542d06ee27808823133571ce38d817',
    'causal/run_causal_benchmark.py':'65bc7d0bdb377b295c9992cf20fc55b1357214b5e6717c3852c110be4bdb6625'}


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--download',action='store_true',help='Fetch only pinned Python sources, not weights')
    args=parser.parse_args()
    assets=[(ROOT/'vendor/constraint_sampling.py',ROOT.parent/'.project_review/eec4300-hypospace/constraint_sampling.py',
             f'https://raw.githubusercontent.com/Chandler-h-blake/eec4300-hypospace/{TEAM_COMMIT}/constraint_sampling.py',TEAM_SHA)]
    assets.extend((ROOT/'third_party/hypospace'/p,ROOT.parent/'HypoSpace_Constraints/third_party/hypospace'/p,
                   f'https://raw.githubusercontent.com/CTT-Pavilion/_HypoSpace/{OFFICIAL_COMMIT}/{p}',h) for p,h in OFFICIAL.items())
    for target,local,url,expected in assets:
        if target.exists():
            if sha(target)!=expected:
                raise ValueError('Existing pinned file differs: '+str(target))
            continue
        target.parent.mkdir(parents=True,exist_ok=True)
        if args.download:
            with urlopen(url,timeout=45) as response:
                content=response.read()
        else:
            content=local.read_bytes()
        import hashlib
        if hashlib.sha256(content).hexdigest()!=expected:
            # Historical Windows snapshots used CRLF. Accept a line-ending
            # conversion ONLY when it reproduces the exact pinned SHA256.
            candidates = [content.replace(b'\r\n', b'\n'),
                          content.replace(b'\r\n', b'\n').replace(b'\n', b'\r\n')]
            content = next((data for data in candidates if hashlib.sha256(data).hexdigest()==expected), None)
            if content is None:
                raise ValueError('Source SHA mismatch: '+url)
        target.write_bytes(content)
    if not (ROOT/'vendor/source.json').exists():
        write(ROOT/'vendor/source.json',{'url':'https://github.com/Chandler-h-blake/eec4300-hypospace',
                                       'commit':TEAM_COMMIT,'files_sha256':{'constraint_sampling.py':TEAM_SHA}})
    print('Pinned small sources ready; no model download or API call')


if __name__=='__main__':
    main()
