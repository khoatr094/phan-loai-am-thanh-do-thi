"""Cloud entry point for the existing Vietnamese Gradio application."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent
os.environ.setdefault('GRADIO_ANALYTICS_ENABLED', 'False')
os.environ.setdefault('MPLBACKEND', 'Agg')
os.environ.setdefault('URBAN_AUDIO_POLICY', 'original')
os.environ.setdefault('GRADIO_TEMP_DIR', str(ROOT / 'cache/uploads'))
os.environ.setdefault('URBAN_SOUND_OUTPUT_DIR', str(ROOT / 'outputs/demo'))


def main():
    from tools.cloud_models import ensure_models
    ensure_models()
    import torch
    torch.set_num_threads(max(1, int(os.environ.get('OMP_NUM_THREADS', '2'))))
    from src.ood_dashboard_ui import build_app
    app = build_app()
    username = os.environ.get('DEMO_USERNAME')
    password = os.environ.get('DEMO_PASSWORD')
    if bool(username) != bool(password):
        raise ValueError('Set both DEMO_USERNAME and DEMO_PASSWORD, or neither.')
    app.launch(
        server_name='0.0.0.0',
        server_port=int(os.environ.get('PORT', '7860')),
        inbrowser=False,
        share=False,
        show_error=False,
        max_file_size='32mb',
        auth=(username, password) if username else None,
        blocked_paths=[str(ROOT / 'models'), str(ROOT / 'configs'),
                       str(ROOT / 'src'), str(ROOT / 'tools')],
    )


if __name__ == '__main__':
    main()
