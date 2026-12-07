"""Copy the suite into an existing FateZero checkout; refuse conflicting files."""
import argparse,shutil
from pathlib import Path
p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--repo',required=True,type=Path)
a=p.parse_args();repo=a.repo.resolve();root=Path(__file__).resolve().parents[1]
if not (repo/'test_fatezero.py').is_file():p.error('Not a FateZero checkout')
pairs=[]
for source,dest in [(root/'data',repo/'data/davis60_8f'),(root/'config',repo/'config/davis60_8f')]:
    for f in source.rglob('*'):
        if f.is_file():pairs.append((f,dest/f.relative_to(source)))
for src,dst in pairs:
    if dst.exists() and dst.read_bytes()!=src.read_bytes():raise FileExistsError(f'Conflicting existing file: {dst}')
for src,dst in pairs:
    dst.parent.mkdir(parents=True,exist_ok=True)
    if not dst.exists():shutil.copy2(src,dst)
print(f'Installed {len(pairs)} files in {repo}; existing matching files retained.')
