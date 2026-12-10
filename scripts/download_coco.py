"""Download official COCO 2017 archives and extract them; preserves archives."""
import argparse
from pathlib import Path
import shutil
import subprocess
import zipfile


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',default='data/coco')
    p.add_argument('--annotations',action='store_true')
    a=p.parse_args()
    root=Path(a.root); root.mkdir(parents=True,exist_ok=True)
    base='https://images.cocodataset.org'
    archives=[('zips/train2017.zip','train2017'),('zips/val2017.zip','val2017')]
    if a.annotations:
        archives.append(('annotations/annotations_trainval2017.zip','annotations'))
    for remote,folder in archives:
        path=root/Path(remote).name
        marker=root/f'.{folder}.complete'
        if marker.exists() and (root/folder).exists():
            continue
        if not shutil.which('curl'):
            raise RuntimeError('Install curl or download from https://cocodataset.org/#download manually')
        part=path.with_suffix('.zip.part')
        if not path.exists():
            subprocess.run(['curl','-fL','--retry','4','-C','-','-o',str(part),f'{base}/{remote}'],check=True)
            part.replace(path)
        with zipfile.ZipFile(path) as z:
            for member in z.infolist():
                if not (root/member.filename).resolve().is_relative_to(root.resolve()):
                    raise ValueError('Unsafe archive member')
            z.extractall(root)
        marker.touch()
        print(f'Extracted {path}')

if __name__=='__main__':
    main()
