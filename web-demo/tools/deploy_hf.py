"""Upload the complete Docker app without putting credentials in files or logs."""
import argparse
from getpass import getpass
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--repo', help='Account/space-name; defaults to your account/urban-sound-demo')
    parser.add_argument('--public', action='store_true')
    args = parser.parse_args()
    try:
        from huggingface_hub import HfApi, get_token
    except ImportError:
        raise SystemExit('Install the deployment client: python -m pip install huggingface_hub')
    from tools.cloud_models import ensure_models
    ensure_models()
    token = get_token() or getpass('Hugging Face write token (hidden): ')
    if not token:
        raise SystemExit('A hosting credential is required; nothing was uploaded.')
    api = HfApi(token=token)
    username = api.whoami()['name']
    repo = args.repo or f'{username}/urban-sound-demo'
    # Never overwrite an existing Space implicitly.
    api.create_repo(repo_id=repo, repo_type='space', space_sdk='docker',
                    private=not args.public, exist_ok=False)
    print('Space created:', 'https://huggingface.co/spaces/' + repo, flush=True)
    api.upload_folder(
        repo_id=repo, repo_type='space', folder_path=ROOT,
        allow_patterns=['app.py', 'Dockerfile', '.dockerignore', 'requirements.txt', 'requirements-linux.lock',
                        'README.md', 'NOTICE.md', 'configs/*.json', 'src/**/*.py', 'src/*.py',
                        'src/_vendor/beats/LICENSE', 'src/_vendor/beats/TORCHAUDIO_LICENSE',
                        'src/*.css', 'src/*.js', 'models/**/*.pt', 'models/ood/*',
                        'tools/*.py'],
        ignore_patterns=['**/__pycache__/**', '*.pyc', '**/desktop.ini'],
        commit_message='Deploy existing Urban Sound demo and pinned model artifacts',
    )
    print('Upload complete. Waiting for the hosting build...', flush=True)
    for _ in range(60):
        runtime = api.get_space_runtime(repo)
        stage = str(runtime.stage)
        print('Hosting:', stage, flush=True)
        if stage == 'RUNNING':
            print('LIVE: https://huggingface.co/spaces/' + repo)
            return
        if stage in ('BUILD_ERROR', 'RUNTIME_ERROR', 'CONFIG_ERROR', 'PAUSED', 'SLEEPING'):
            raise SystemExit('Hosting stopped at ' + stage + '; inspect Space logs.')
        time.sleep(20)
    raise SystemExit('Uploaded, but build not yet verified. Check the Space build logs.')


if __name__ == '__main__':
    main()
