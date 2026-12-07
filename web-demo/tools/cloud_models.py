"""Check pinned weights, optionally installing the approved bundle over HTTPS."""
import json
import os
from pathlib import Path
import tempfile
from urllib.parse import urlparse
from urllib.request import urlopen

from .prepare_models import digest, install

ROOT = Path(__file__).resolve().parents[1]


def manifest():
    return json.loads((ROOT / 'configs/model_manifest.json').read_text(encoding='utf-8'))['files']


def verify():
    for item in manifest():
        path = ROOT / item['path']
        if not path.is_file() or path.stat().st_size != item['bytes'] or digest(path) != item['sha256']:
            raise ValueError('Missing or incorrect pinned model: ' + item['path'])


def ensure_models():
    try:
        verify()
        return
    except ValueError:
        url = os.environ.get('MODEL_BUNDLE_URL', '')
        if not url:
            raise ValueError('Include models/ or set MODEL_BUNDLE_URL to the approved weight ZIP.') from None
    if urlparse(url).scheme != 'https':
        raise ValueError('MODEL_BUNDLE_URL must use HTTPS.')
    # The approved archive is approximately 372 MB uncompressed.
    limit = sum(item['bytes'] for item in manifest()) + 16 * 1024 * 1024
    with tempfile.TemporaryDirectory() as directory:
        archive = Path(directory) / 'models.zip'
        with urlopen(url, timeout=180) as response, archive.open('wb') as output:
            if urlparse(response.geturl()).scheme != 'https':
                raise ValueError('Model download redirected outside HTTPS.')
            count = 0
            while chunk := response.read(4 * 1024 * 1024):
                count += len(chunk)
                if count > limit:
                    raise ValueError('Model bundle exceeds expected size.')
                output.write(chunk)
        install(archive)
    verify()


if __name__ == '__main__':
    ensure_models()
    print('All five pinned model artifacts verified.')
