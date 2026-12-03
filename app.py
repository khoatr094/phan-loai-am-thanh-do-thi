"""Ứng dụng phân loại âm thanh: python app.py."""
import argparse
import os
import socket
from pathlib import Path

os.environ.setdefault('GRADIO_ANALYTICS_ENABLED', 'False')
_audio_cache = Path(__file__).resolve().parent / 'cache/gradio_app'
_audio_cache.mkdir(parents=True, exist_ok=True)
os.environ.setdefault('GRADIO_TEMP_DIR', str(_audio_cache))

import torch
from src.ood_dashboard_ui import build_app


def is_port_free(port: int, host: str = '127.0.0.1') -> bool:
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            s.settimeout(0.5)
            return s.connect_ex((host, port)) != 0
    except Exception:
        return True


def find_free_port(start_port: int = 7870, max_attempts: int = 50) -> int:
    for port in range(start_port, start_port + max_attempts):
        if is_port_free(port):
            return port
    return start_port


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--port', type=int, default=None, help='Cổng chạy ứng dụng')
    parser.add_argument('--no-browser',action='store_true',help='Không tự mở trình duyệt khi khởi động')
    args = parser.parse_args()

    port = args.port if args.port is not None else find_free_port(7870)
    print(f"\n=======================================================")
    print(f"  🚀 Ung dung dang khoi dong...")
    print(f"  👉 Link 1: http://localhost:{port}")
    print(f"  👉 Link 2: http://127.0.0.1:{port}")
    print(f"=======================================================\n")

    torch.set_num_threads(min(4, torch.get_num_threads()))
    app = build_app()
    # Finish one-time initialization before accepting browser predictions.
    # Keep this in main(): spawned inference processes must not launch workers.
    from src.inference_worker import WORKER
    from src import ood_engine
    print(f"BEATs: {ood_engine.BEATS_PROFILE['name']} | checkpoint: {ood_engine.CHECKPOINTS['beats']}",flush=True)
    available=ood_engine.availability()
    ready=available.loc[available.ready,'model'].tolist()
    initial=['beats'] if 'beats' in ready else ready[:1]
    if initial:
        print('Dang nap mo hinh, vui long cho ung dung san sang...',flush=True)
        try:
            for _ in WORKER.execute('initialize',initial):pass
            print('Mo hinh da san sang.',flush=True)
        except Exception as exc:
            WORKER.close()
            print(f'Chua nap truoc duoc mo hinh: {exc}. Co the thu lai trong giao dien.',flush=True)
    app.launch(
        server_name='0.0.0.0',
        server_port=port,
        inbrowser=not args.no_browser,
        show_error=True
    )


if __name__ == '__main__':
    main()
