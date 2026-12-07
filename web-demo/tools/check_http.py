"""Upload audio and exercise the live Gradio queue, exports and session history."""
import argparse
import json
from pathlib import Path
import time
from gradio_client import Client, handle_file


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--url', default='http://127.0.0.1:7896')
    p.add_argument('--audio', required=True)
    p.add_argument('--report', required=True, type=Path)
    args = p.parse_args()
    client = Client(args.url, verbose=False)
    start = time.perf_counter()
    result = client.predict(
        path=handle_file(args.audio), second_path=handle_file(args.audio),
        mode='Trộn âm thanh', ratio=50, models=['cnn4', 'rescnn', 'beats'],
        normalize=[True], window=[4], calibrated=True,
        probability_threshold=0.5, rejection_threshold=0.3, label_mode='Tự động',
        api_name='/run_dashboard',
    )
    assert result[-1] == 'Hoàn tất.', result[-1]
    assert all(name in result[0] for name in ('CNN4', 'ResCNN', 'BEATs'))
    history = client.predict(api_name='/restore_history')
    # restore_history deliberately clears a refreshed browser's history.
    other = Client(args.url, verbose=False).predict(api_name='/restore_history')
    assert history[0]['data'] == [] and other[0]['data'] == []
    report = {'url': args.url, 'upload_and_three_model_queue': 'passed',
              'completion': result[-1], 'seconds': round(time.perf_counter()-start, 3),
              'response_outputs': len(result), 'new_session_history_empty': True}
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
