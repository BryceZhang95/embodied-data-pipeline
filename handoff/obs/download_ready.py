"""Download one advertised LeRobot and verify its manifest. Requires rclone remote obs:."""
import argparse
import json
from pathlib import Path
import subprocess


def run(*args):
    return subprocess.check_output(['rclone', *args], text=True)

def download(base, unit, destination):
    base = base.rstrip("/")
    if not base.startswith("obs:"):
        raise ValueError("Expected an rclone obs: release root")
    if Path(unit).name != unit or unit in ('', '.', '..'):
        raise ValueError('Provide a LeRobot directory name')
    marker = json.loads(run('cat', f'{base}/ready/standard_v3/{unit}.json'))
    files = marker['files']
    if (marker['schema_version'] != 1 or marker['lerobot'] != unit or
        marker['data_prefix'] != f"obs://{base.split(':',1)[1]}/standard_v3/{unit}/" or
        not files or len(files) != marker['file_count'] or sum(files.values()) != marker['total_bytes']):
        raise ValueError('Inconsistent manifest')
    for rel, size in files.items():
        if Path(rel).is_absolute() or '..' in Path(rel).parts or type(size) is not int or size < 0:
            raise ValueError(f'Invalid entry: {rel}')
    dest = destination / unit
    dest.mkdir(parents=True, exist_ok=True)
    subprocess.run(['rclone','copy', f'{base}/standard_v3/{unit}', str(dest)], check=True)
    got = {p.relative_to(dest).as_posix(): p.stat().st_size for p in dest.rglob('*') if p.is_file()}
    if got != files:
        examples = sorted(k for k in got.keys() | files.keys() if got.get(k) != files.get(k))[:5]
        raise ValueError(f'Local copy differs from manifest: {examples}')
    print(f'{unit}: verified {len(files)} files, {sum(files.values())} bytes')

if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('base'); parser.add_argument('unit'); parser.add_argument('destination',type=Path)
    args=parser.parse_args(); download(args.base,args.unit,args.destination)
