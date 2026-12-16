#!/usr/bin/env python3
"""Add newly decoded SSTV pictures to w2asm.com/sstv and push.

Runs on the receiving machine from a timer; install-publisher.sh sets it up.

  publish.py            publish anything new
  publish.py --dry-run  show what would be published, change nothing

It works in its own clone of the site, which it resets on every run, so don't
edit there. To take a picture off the site, delete its entry in decodes.json and
its file in img/ anywhere else and push: a file that was ever in the repository
is never added again. To name a station, add "call" to its entry.

Nothing about where the station is gets published: an entry holds only time,
frequency and mode, and all metadata is stripped from the picture files.
"""
import argparse
import fcntl
import hashlib
import json
import re
import struct
import subprocess
import sys
import tempfile
import zlib
from datetime import datetime
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
EXPORT = Path.home() / 'd/hackrf-web/tools/export_sstv.py'
MIN_SYNC = 15       # percent of lines that kept sync; below this it's mostly noise
SAME_PICTURE = 30   # seconds; two decodes starting this close are one picture
NAME = re.compile(r'[A-Za-z0-9][A-Za-z0-9._-]*\.png')


def git(*args, check=True):
    r = subprocess.run(['git', '-C', str(REPO), *args], capture_output=True, text=True)
    if check and r.returncode:
        sys.exit(f'git {args[0]} failed: {r.stderr.strip()}')
    return r


def png_parts(data):
    """Return (PNG with only the picture in it, hash of the picture)."""
    if data[:8] != b'\x89PNG\r\n\x1a\n':
        raise ValueError('not a PNG')
    out, idat, header, pos = data[:8], b'', b'', 8
    while pos < len(data):
        size, kind = struct.unpack('>I4s', data[pos:pos + 8])
        chunk = data[pos:pos + size + 12]
        if len(chunk) < size + 12:
            raise ValueError('PNG is cut short')
        if kind in (b'IHDR', b'PLTE', b'IDAT', b'IEND'):
            out += chunk
        if kind == b'IHDR':
            header = chunk
        if kind == b'IDAT':
            idat += chunk[8:-4]
        pos += size + 12
        if kind == b'IEND':
            return out, hashlib.sha256(header + zlib.decompress(idat)).hexdigest()
    raise ValueError('PNG is cut short')


def too_noisy(d):
    if d.get('noise') or d.get('quality') not in ('good', 'partial'):
        return True
    m = re.search(r'(\d+)% of lines synced', d.get('detail') or '')
    return bool(m) and int(m.group(1)) < MIN_SYNC


def start(iso):
    return datetime.fromisoformat(iso.replace('Z', '+00:00'))


def entry(d):
    e = {
        'file': d['file'],
        'time': d['start_utc'],
        'freq_hz': int(d['freq_hz']),
        'mode': re.sub(r'(?<=[a-zA-Z])(?=\d)|(?<=[a-z])(?=[A-Z])', ' ', d['mode']),
    }
    call = (d.get('callsign') or '').upper()
    if re.fullmatch(r'[A-Z0-9/]{3,12}', call):
        e['call'] = call
    return e


def find_new(export_dir, entries):
    """Yield (entry, clean PNG) for each picture the site doesn't have."""
    img = REPO / 'sstv/img'
    ever = git('log', '--format=', '--no-renames', '--name-only', '--diff-filter=A', '--', 'sstv/img').stdout
    names = {Path(p).name for p in ever.split('\n') if p} | {e['file'] for e in entries}
    hashes = {png_parts(p.read_bytes())[1] for p in img.glob('*.png')}
    times = [(start(e['time']), e.get('freq_hz')) for e in entries if e.get('time')]

    listing = json.loads((export_dir / 'decodes.json').read_text())
    for d in sorted(listing['decodes'], key=lambda d: d['start_utc']):
        name = d['file']
        if name in names:
            continue
        if not NAME.fullmatch(name):
            print(f'skip {name!r}: unexpected file name')
            continue
        if too_noisy(d):
            print(f'skip {name}: mostly noise ({d.get("detail")})')
            continue
        try:
            png, digest = png_parts((export_dir / name).read_bytes())
        except (OSError, ValueError, zlib.error, struct.error) as err:
            print(f'skip {name}: {err}')
            continue
        e = entry(d)
        t = start(e['time'])
        if digest in hashes or any(
                f == e['freq_hz'] and abs((t - u).total_seconds()) < SAME_PICTURE for u, f in times):
            print(f'skip {name}: already on the site')
            continue
        names.add(name)
        hashes.add(digest)
        times.append((t, e['freq_hz']))
        yield e, png


def push():
    for _ in range(3):
        if git('push', '-q', 'origin', 'HEAD:main', check=False).returncode == 0:
            return
        git('pull', '-q', '--rebase', 'origin', 'main')   # someone else pushed first
    sys.exit('could not push; will try again on the next run')


def main():
    ap = argparse.ArgumentParser(description='Publish new SSTV decodes to w2asm.com/sstv')
    ap.add_argument('--dry-run', action='store_true', help='show what is new, change nothing')
    ap.add_argument('--export', type=Path, default=EXPORT, help='path of export_sstv.py')
    a = ap.parse_args()

    if git('config', '--get', 'sstv.publisher', check=False).stdout.strip() != 'true':
        sys.exit(f"{REPO} isn't the publisher's own clone; run sstv/install-publisher.sh")
    lock = open(REPO / '.git/sstv-publish.lock', 'w')
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        sys.exit('another run is in progress')

    # Clear anything a killed run left behind, then catch up with the site.
    git('rebase', '--abort', check=False)
    git('reset', '-q', '--hard')
    git('clean', '-fdq', 'sstv')
    git('pull', '-q', '--rebase', 'origin', 'main')

    path = REPO / 'sstv/decodes.json'
    entries = json.loads(path.read_text())
    with tempfile.TemporaryDirectory(prefix='sstv-') as tmp:
        r = subprocess.run([sys.executable, str(a.export), tmp], capture_output=True, text=True)
        if r.returncode:
            sys.exit(f'export failed: {(r.stderr or r.stdout).strip()[-500:]}')
        new = list(find_new(Path(tmp), entries))

    for e, _ in new:
        print(('would add ' if a.dry_run else 'add ') + e['file'])
    if a.dry_run:
        print(f'{len(new)} new')
        return
    if new:
        (REPO / 'sstv/img').mkdir(exist_ok=True)
        for e, png in new:
            (REPO / 'sstv/img' / e['file']).write_bytes(png)
            entries.append(e)
        path.write_text('[\n' + ',\n'.join('  ' + json.dumps(e) for e in entries) + '\n]\n')
        git('add', 'sstv/decodes.json', 'sstv/img')
        n = len(new)
        git('commit', '-q', '-m', f'SSTV: {n} new picture{"" if n == 1 else "s"}')
    # Also sends a commit that an earlier run couldn't push.
    if git('rev-list', '--count', 'origin/main..HEAD').stdout.strip() != '0':
        push()
        print('pushed')


if __name__ == '__main__':
    main()
