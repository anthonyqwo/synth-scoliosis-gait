"""Build an allow-listed code-only ZIP for a private training machine."""
import hashlib
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

ROOT = Path(__file__).resolve().parents[1]
UP = 'third_party/OpenGait/'
INCLUDE = ['README.md', 'RESEARCH_PLAN_3D.md', 'research/README.md', 'research/*.py',
           'TEAM.md', 'TASKS.md', 'CONTRIBUTING.md', 'requirements-geometry.txt',
           'requirements.txt', 'constraints.txt', 'pipeline.py', 'test_pipeline.py',
           'data/README.md', 'scripts/*.py', 'synthgait/*.py', 'configs/experiments.yaml',
           'configs/sconet/*.yaml', UP+'README.md', UP+'opengait/**/*.py',
           UP+'configs/default.yaml', UP+'datasets/Scoliosis1K/*.json', UP+'datasets/Scoliosis1K/README.md']


def main():
    out = ROOT/'output/synth-scoliosis-gait-portable.zip'
    out.parent.mkdir(exist_ok=True)
    files = []
    for pattern in INCLUDE:
        matches = sorted(ROOT.glob(pattern))
        if not matches:
            raise FileNotFoundError(pattern)
        files.extend(matches)
    with ZipFile(out,'w',compression=ZIP_DEFLATED) as z:
        for p in files:
            z.write(p, 'synth-scoliosis-gait/'+p.relative_to(ROOT).as_posix())
    with ZipFile(out) as z:
        if z.testzip() or len(z.namelist()) != len(files):
            raise ValueError('Invalid archive')
    print(out, len(files), 'files')
    print('SHA256', hashlib.sha256(out.read_bytes()).hexdigest())


if __name__ == '__main__':
    main()
