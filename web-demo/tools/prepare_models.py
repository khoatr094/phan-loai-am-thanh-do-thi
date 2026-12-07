"""Install only the five approved artifacts from a local ZIP; verify SHA-256 first."""
import argparse
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import tempfile
import zipfile

ROOT = Path(__file__).resolve().parents[1]


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(4 * 1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def install(archive):
    items = json.loads((ROOT / 'configs/model_manifest.json').read_text(encoding='utf-8'))['files']
    pending = []
    try:
        with zipfile.ZipFile(archive) as z:
            for item in items:
                rel = PurePosixPath(item['path'])
                if rel.is_absolute() or '..' in rel.parts or rel.parts[0] != 'models':
                    raise ValueError('Invalid manifest path')
                target = (ROOT / Path(*rel.parts)).resolve()
                if not target.is_relative_to(ROOT):
                    raise ValueError('Destination escapes the project')
                if target.is_file() and target.stat().st_size == item['bytes'] and digest(target) == item['sha256']:
                    print('Already verified:', rel)
                    continue
                matches = []
                for entry in z.infolist():
                    entry_path = PurePosixPath(entry.filename.replace('\\', '/'))
                    if entry_path.is_absolute() or '..' in entry_path.parts:
                        continue
                    if tuple(entry_path.parts[-len(rel.parts):]) == rel.parts and not entry.is_dir():
                        matches.append(entry)
                if len(matches) != 1 or matches[0].file_size != item['bytes']:
                    raise ValueError('Missing, ambiguous, or wrong-sized artifact: ' + str(rel))
                target.parent.mkdir(parents=True, exist_ok=True)
                fd, name = tempfile.mkstemp(prefix='.prepare-', dir=target.parent)
                temporary = Path(name)
                pending.append((temporary, target))
                h = hashlib.sha256()
                count = 0
                with os.fdopen(fd, 'wb') as out, z.open(matches[0]) as stream:
                    for chunk in iter(lambda: stream.read(4 * 1024 * 1024), b''):
                        count += len(chunk)
                        if count > item['bytes']:
                            raise ValueError('Artifact larger than manifest: ' + str(rel))
                        h.update(chunk)
                        out.write(chunk)
                if count != item['bytes'] or h.hexdigest() != item['sha256']:
                    raise ValueError('Checksum mismatch: ' + str(rel))
            # No installed artifact is changed until all staged artifacts pass verification.
            for temporary, target in pending:
                os.replace(temporary, target)
                print('Installed:', target.relative_to(ROOT))
    finally:
        for temporary, _ in pending:
            temporary.unlink(missing_ok=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--zip', required=True, type=Path, dest='archive')
    args = parser.parse_args()
    install(args.archive)
