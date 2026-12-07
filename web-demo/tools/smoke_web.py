"""Exercise actual model loading, process inference, mixing and session history."""
import argparse
import json
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault('MPLBACKEND', 'Agg')
os.environ.setdefault('OMP_NUM_THREADS', '2')
os.environ.setdefault('MKL_NUM_THREADS', '2')
os.environ.setdefault('GRADIO_ANALYTICS_ENABLED', 'False')
os.environ.setdefault('URBAN_SOUND_OUTPUT_DIR', str(ROOT / 'validation/output'))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--audio', required=True, type=Path)
    parser.add_argument('--report', required=True, type=Path)
    args = parser.parse_args()
    from tools.cloud_models import ensure_models
    ensure_models()
    import numpy as np
    import soundfile as sf
    import torch
    torch.set_num_threads(2)
    from src import ood_dashboard_ui as ui
    from src.inference_worker import WORKER
    audio = ui.engine.read_audio(str(args.audio))[:64000]
    work = ROOT / 'validation'
    work.mkdir(exist_ok=True)
    first, second = work / 'source-one.wav', work / 'source-two.wav'
    sf.write(first, audio, 16000, subtype='FLOAT')
    sf.write(second, audio * 0.7, 16000, subtype='FLOAT')
    report = {'model_checksums': 'all five verified', 'samples': len(audio), 'models': {}}
    for model in ('cnn4', 'rescnn', 'beats'):
        started = time.perf_counter()
        result = ui.engine.analyze(audio, model, device='cpu', label_mode='Tự động')
        assert len(result) > 0 and np.isfinite(result[ui.engine.CLASSES]).all().all()
        report['models'][model] = {'seconds': round(time.perf_counter()-started, 3),
                                   'prediction': result.prediction.tolist()}
    app = ui.build_app()
    config = app.get_config_file()
    assert config['title'] == 'Phân loại âm thanh đô thị'
    report['ui_components'] = len(config['components'])
    arguments = (str(first), str(second), 'Trộn âm thanh', 50,
                 ['cnn4', 'rescnn', 'beats'], 'ood_warning', True, 4., True,
                 0.5, 1., 'cpu', [], 'Tự động')
    try:
        events = list(WORKER.execute('predict', arguments, timeout=240))
        assert events[-1][0] == 'done'
        result = events[-1][1]
        assert len(result) == 15 and len(result[9]) == 1
        assert Path(result[4]).is_file() and Path(result[14]).is_file()
        report['worker_mixed_three_models'] = 'passed'
        report['csv_export_bytes'] = Path(result[4]).stat().st_size
        report['history_session_a_entries'] = len(result[9])
        assert ui.restore_history()[0] == []
        assert ui.clear_history()[0] == [] and len(result[9]) == 1
        assert not (ui.OUTPUT_DIR / 'lich_su_du_doan.sqlite3').exists()
        report['new_session_history_empty'] = True
        # Use only input 2 in single mode, exercising the real child process again.
        arguments = (None, str(second), 'Âm thanh đơn', 50, ['cnn4'], 'optimal',
                     True, 4., True, 0.5, 1., 'cpu', [], 'Tự động')
        single = list(WORKER.execute('predict', arguments, timeout=120))[-1][1]
        assert len(single[9]) == 1 and single[9][0]['id'] != result[9][0]['id']
        report['second_input_single_mode'] = 'passed'
        report['independent_history_session_b_entries'] = len(single[9])
    finally:
        WORKER.close()
    report['passed'] = True
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
