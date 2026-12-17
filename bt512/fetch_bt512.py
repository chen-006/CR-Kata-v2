"""Download, verify and unpack the frozen CR-BT512 Wave-3 v1 benchmark package.

Standard library only. Proxies are taken from HTTPS_PROXY / HTTP_PROXY as usual.

    python fetch_bt512.py D:/CR-BT512-root                 # download + verify + unpack
    python fetch_bt512.py D:/CR-BT512-root --zip path.zip  # use a zip you already have

After unpacking, run `benchmark.py check` inside <dest>/CR-BT512 (see bt512/README.md).
"""
import argparse, hashlib, os, sys, tempfile, urllib.request, zipfile
from pathlib import Path, PurePosixPath

NAME = 'CR-BT512-Wave3-v1.zip'
URL = 'https://github.com/chen-006/CR-Kata-v2/releases/download/bt512-wave3-v1/' + NAME
ZIP_SHA256 = '362f82a9a7e2c0e59bb1dec90acaf0aa51acc3d61ee0b874a79f8ee95ee5fe2b'
SUMS_FILES = 378


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def download(dest):
    print('Downloading', URL)
    part = dest.with_suffix('.part')
    with urllib.request.urlopen(URL) as r, open(part, 'wb') as f:
        total, done = int(r.headers.get('Content-Length') or 0), 0
        for block in iter(lambda: r.read(1 << 22), b''):
            f.write(block)
            done += len(block)
            if total:
                print(f'\r  {done / 2**20:,.0f} / {total / 2**20:,.0f} MiB', end='', flush=True)
    print()
    part.replace(dest)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('dest', type=Path, help='short, ordinary directory (not under %%TEMP%%)')
    p.add_argument('--zip', type=Path, help='existing copy of ' + NAME)
    a = p.parse_args()
    dest = a.dest.resolve()
    temp = Path(tempfile.gettempdir()).resolve()
    if dest == temp or temp in dest.parents:
        sys.exit('Refusing to unpack under the temp directory: antivirus or ACLs there can block '
                 'the bundled examiner executables (seen as WinError 5 / Permission denied).')
    dest.mkdir(parents=True, exist_ok=True)
    zpath = a.zip.resolve() if a.zip else dest / NAME
    if not zpath.exists():
        download(zpath)
    got = sha256(zpath)
    if got != ZIP_SHA256:
        sys.exit(f'Zip SHA-256 mismatch: {got} (expected {ZIP_SHA256})')
    print('Zip SHA-256 OK')
    root = dest / 'CR-BT512'
    if root.exists():
        sys.exit(f'{root} already exists; choose an empty destination.')
    with zipfile.ZipFile(zpath) as z:
        for n in z.namelist():
            pp = PurePosixPath(n)
            if pp.is_absolute() or '..' in pp.parts or ':' in n or pp.parts[0] != 'CR-BT512':
                sys.exit('Unexpected path in zip: ' + n)
        z.extractall(dest)
    lines = (root / 'SHA256SUMS.txt').read_text(encoding='utf-8').splitlines()
    for line in lines:
        want, name = line.split('  ', 1)
        if sha256(root / name) != want:
            sys.exit('File changed: ' + name)
    if len(lines) != SUMS_FILES:
        sys.exit(f'Expected {SUMS_FILES} entries in SHA256SUMS.txt, found {len(lines)}')
    print(f'Package SHA-256 OK: {len(lines)} files')
    print(f'Next: cd "{root}" ; python benchmark.py check')


if __name__ == '__main__':
    main()
