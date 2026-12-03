"""Validate source, notebook syntax and (optionally) the exact model artifacts."""
import argparse
import ast
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]


def check(with_models=False):
    python_count = notebook_count = 0
    for folder in ['src', 'tools', 'training']:
        for path in (ROOT / folder).rglob('*.py'):
            ast.parse(path.read_text(encoding='utf-8-sig'), filename=str(path.relative_to(ROOT)))
            python_count += 1
    ast.parse((ROOT / 'app.py').read_text(encoding='utf-8-sig'), filename='app.py')
    python_count += 1
    for path in (ROOT / 'notebooks').glob('*.ipynb'):
        nb = json.loads(path.read_text(encoding='utf-8'))
        for cell in nb['cells']:
            if cell['cell_type'] == 'code':
                if cell.get('outputs') or cell.get('execution_count') is not None:
                    raise ValueError('Notebook contains execution output: ' + path.name)
                ast.parse(''.join(cell['source']), filename=path.name)
        notebook_count += 1
    if notebook_count != 4:
        raise ValueError('Expected four final notebooks')
    profile = json.loads((ROOT / 'configs/beats.json').read_text(encoding='utf-8'))
    expected = ['car_horn', 'children_playing', 'dog_bark', 'gun_shot', 'jackhammer', 'siren', 'street_music']
    if profile['classes'] != expected or profile['max_labels'] != 3:
        raise ValueError('Incorrect class order or maximum label count')
    if with_models:
        items = json.loads((ROOT / 'configs/model_manifest.json').read_text(encoding='utf-8'))['files']
        for item in items:
            path = ROOT / item['path']
            if not path.is_file() or path.stat().st_size != item['bytes']:
                raise ValueError('Missing or wrong-sized model: ' + item['path'])
            h = hashlib.sha256()
            with path.open('rb') as stream:
                for chunk in iter(lambda: stream.read(4 * 1024 * 1024), b''):
                    h.update(chunk)
            if h.hexdigest() != item['sha256']:
                raise ValueError('Model checksum mismatch: ' + item['path'])
        print('Five model artifacts verified.')
    print(f'OK: {python_count} Python files, {notebook_count} clean notebooks, correct seven-class configuration.')
    if not with_models:
        print('Model weights were not checked; use --with-models after installing the separate weight ZIP.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--with-models', action='store_true')
    args = parser.parse_args()
    try:
        check(args.with_models)
    except (ValueError, OSError, SyntaxError, KeyError) as exc:
        print('ERROR:', exc, file=sys.stderr)
        sys.exit(1)
