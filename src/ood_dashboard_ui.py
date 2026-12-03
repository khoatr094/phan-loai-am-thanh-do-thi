"""Vietnamese comparison dashboard for all three FULL-export models."""
from __future__ import annotations
import html
import os
import tempfile
import hashlib
import re
import uuid
import time
import queue
import threading
from pathlib import Path
from functools import lru_cache
from datetime import datetime, timezone, timedelta
import gradio as gr
import librosa
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import soundfile as sf
from . import ood_engine as engine
from .prediction_history import HistoryStore
from .prediction_jobs import JobRegistry, JobCancelled
from . import app_audio_policy as audio_policy
OUTPUT_DIR = Path(os.environ.get('URBAN_SOUND_OUTPUT_DIR', str(engine.ROOT / 'outputs/ood_app'))).resolve()
NAMES = {'cnn4': 'CNN4', 'rescnn': 'ResCNN', 'beats': 'BEATs'}
EMPTY_RESULT = '<div class="result-empty"><h2>Sẵn sàng phân tích</h2></div>'
EMPTY_PROBABILITIES = '<p class="placeholder">Xác suất phân loại sẽ hiển thị tại đây.</p>'
HISTORY_HEADERS = ['Thời gian', 'Chế độ', 'Mô hình', '3 lớp cao nhất (%)', 'Kết quả', 'Chuẩn hóa trước phổ', 'Cửa sổ (giây)', 'Ngưỡng xác suất nhãn', 'Ngưỡng từ chối', 'Tỷ lệ trộn', 'Thời gian xử lý (giây)', 'Tên âm thanh']
JOBS = JobRegistry()
PREP_JOBS = JobRegistry()
plt.rcParams['font.family'] = 'Times New Roman'
METHOD_LABELS = {'ood_warning': 'Cảnh báo OOD BEATs (không từ chối)', 'optimal': 'Tối ưu hóa', 'mahalanobis': 'Mahalanobis', 'cosine': 'Cosine', 'confidence': 'Confidence'}

@lru_cache(maxsize=4)
def _decoded_audio(path, modified, size):
    return engine.read_audio(path)

def read_cached_audio(path):
    if not path:
        raise ValueError('Hãy chọn tệp âm thanh.')
    info = Path(path).stat()
    return _decoded_audio(str(path), info.st_mtime_ns, info.st_size)

def prepared_audio(path, second_path, mode, ratio):
    message = input_requirement(path, second_path, mode)
    if message:
        raise ValueError(message)
    a = read_cached_audio(path if mode == 'Trộn âm thanh' else path or second_path)
    b = read_cached_audio(second_path) if mode == 'Trộn âm thanh' else None
    return (a, b, engine.mix_by_ratio(a, b, ratio) if b is not None else audio_policy.single(a))

def input_requirement(path, second_path, mode):
    if mode != 'Trộn âm thanh':
        return None if path or second_path else 'Hãy thêm tệp vào ô âm thanh 1 hoặc âm thanh 2.'
    if not path:
        return 'Chưa có tệp âm thanh 1. Hãy thêm tệp vào ô âm thanh 1.'
    if mode == 'Trộn âm thanh' and (not second_path):
        return 'Chế độ Trộn âm thanh cần 2 tệp. Hãy thêm âm thanh 2 hoặc chọn Âm thanh đơn (Ctrl+Alt+M).'
    return None

def save_playback(audio, source_names=None):
    """Retain the exact tested signal independently of temporary input uploads."""
    folder = OUTPUT_DIR / 'nghe_thu'
    folder.mkdir(parents=True, exist_ok=True)
    key = hashlib.sha256(b'v9-float32:' + audio.tobytes()).hexdigest()[:24]
    folder = folder / key
    folder.mkdir(parents=True, exist_ok=True)
    names = [re.sub('[<>:"/\\\\|?*\\x00-\\x1f]', '_', Path(str(name)).stem).strip(' .')[:80] for name in source_names or [] if name]
    filename = True
    path_units = len(str(folder.resolve()).encode('utf-16-le')) // 2
    available = 240 - path_units - 1 - 4
    if available < 16:
        raise ValueError('Đường dẫn lưu âm thanh quá dài. Hãy đặt thư mục dự án ở đường dẫn ngắn hơn.')
    if len(filename.encode('utf-16-le')) // 2 > available:
        suffix = '_' + hashlib.sha256(filename.encode('utf-8')).hexdigest()[:12]
        prefix = filename
        while len((prefix + suffix).encode('utf-16-le')) // 2 > available:
            prefix = prefix[:-1]
        filename = prefix.rstrip(' .') + suffix
    target = folder / f'{filename}.wav'
    if not target.exists():
        temporary = target.with_name(f'.{uuid.uuid4().hex}.tmp.wav')
        try:
            sf.write(temporary, audio, 16000, subtype='FLOAT')
            with temporary.open('r+b') as saved:
                import os
                os.fsync(saved.fileno())
            try:
                temporary.replace(target)
            except (PermissionError, FileExistsError):
                if not target.is_file():
                    raise
        finally:
            temporary.unlink(missing_ok=True)
    return str(target)

def history_rows(history):
    return [[entry.get(key, '') for key in ('time', 'mode', 'models', 'top3', 'result', 'normalize', 'window', 'probability_threshold', 'rejection_threshold', 'ratio', 'processing_seconds')] + [history_audio_filename(entry)] for entry in history or []]

def history_audio_filename(entry):
    if entry.get('audio_filename'):
        return entry['audio_filename']
    if entry.get('mode') == 'Trộn âm thanh' and entry.get('mixed_filename'):
        return entry['mixed_filename']
    if entry.get('mode') != 'Trộn âm thanh' and entry.get('source_1'):
        return entry['source_1']
    return Path(entry['audio_path']).name if entry.get('audio_path') else ''

def history_store():
    return HistoryStore(OUTPUT_DIR / 'lich_su_du_doan.sqlite3')

def restore_history():
    history = history_store().load()
    for entry in history:
        if entry.get('top3'):
            continue
        previous = OUTPUT_DIR / f"{Path(entry['id']).name}.csv"
        if previous.is_file():
            try:
                data = pd.read_csv(previous, usecols=['Mô hình', *engine.VI])
                text = []
                for name, part in data.groupby('Mô hình', sort=False):
                    means = part[engine.VI].mean().sort_values(ascending=False, kind='stable').head(3)
                    text.append(f'{name}: ' + ' · '.join((f'{label} {value * 100:.1f}%' for label, value in means.items())))
                entry['top3'] = '\n'.join(text)
                history_store().add(entry)
            except (ValueError, OSError):
                pass
    selected = history[0]['id'] if history else None
    audio = history[0]['audio_path'] if history and Path(history[0]['audio_path']).is_file() else None
    return (history, history_rows(history), gr.update(choices=history_choices(history), value=selected), audio)

def clear_history():
    history_store().clear()
    return ([], [], gr.update(choices=[], value=None), None, None)

def source_filename(path):
    if isinstance(path, dict):
        return True
    return Path(path).name if path else 'Chưa chọn tệp'

def history_choices(history):
    return [(f"{entry['time']} · {entry['models']} · {entry['normalize']} chuẩn hóa · {entry['window']:g} giây", entry['id']) for entry in history or []]

def history_playback(entry_id, history):
    if not entry_id:
        return None
    entry = next((item for item in history or [] if item['id'] == entry_id), None)
    if entry is None or not Path(entry['audio_path']).is_file():
        raise gr.Error('Không tìm thấy âm thanh của lần dự đoán này.')
    return entry['audio_path']

def select_history_row(history, event: gr.SelectData):
    index = event.index[0] if isinstance(event.index, (list, tuple)) else event.index
    if not history or index is None or index < 0 or (index >= len(history)):
        return (gr.skip(), gr.skip())
    entry = history[index]
    return (entry['id'], history_playback(entry['id'], history))

def preview_audio(path, second_path, mode, ratio):
    """Update playback immediately after an input changes."""
    if input_requirement(path, second_path, mode):
        return None
    try:
        _, _, audio = prepared_audio(path, second_path, mode, ratio)
        return save_playback(audio, [path, second_path] if mode == 'Trộn âm thanh' else [path or second_path])
    except Exception as exc:
        raise gr.Error(f'Không tạo được âm thanh nghe thử: {exc}') from exc

def waveform_html(audio, player_id):
    if audio is None or not len(audio):
        return ''
    samples = np.asarray(audio, dtype=np.float32)
    peaks = np.array([np.max(np.abs(part)) if len(part) else 0.0 for part in np.array_split(samples, 80)])
    heights = np.maximum(2, peaks / max(float(peaks.max()), 1e-08) * 48)
    bars = ''.join((f'<rect x="{i * 6 + 1}" y="{(54 - h) / 2:.2f}" width="3" height="{h:.2f}" rx="1"/>' for i, h in enumerate(heights)))
    return f'<div class="urban-waveform" data-player-id="{player_id}" role="slider" tabindex="0" aria-label="Dạng sóng âm thanh, bấm để tua" aria-valuemin="0" aria-valuemax="100" aria-valuenow="0"><svg viewBox="0 0 480 54" preserveAspectRatio="none" aria-hidden="true">{bars}</svg></div>'

def preview_bundle(path, second_path, mode, ratio):
    try:
        a = read_cached_audio(path) if path else None
        b = read_cached_audio(second_path) if second_path else None
        wave_a, wave_b = (waveform_html(a, 'audio-one'), waveform_html(b, 'audio-two'))
        if input_requirement(path, second_path, mode):
            return (None, wave_a, wave_b, '', 'Chưa có âm thanh trộn')
        mixed = engine.mix_by_ratio(a, b, ratio) if mode == 'Trộn âm thanh' else audio_policy.single(a if a is not None else b)
        target = save_playback(mixed, [path, second_path] if mode == 'Trộn âm thanh' else [path or second_path])
        return (target, wave_a, wave_b, waveform_html(mixed, 'preview-audio'), Path(target).name)
    except Exception as exc:
        raise gr.Error(f'Không tạo được âm thanh nghe thử: {exc}') from exc

def load_analyses(opened, path, second_path, mode, ratio, saved):
    if opened:
        return (False, gr.update(visible=False), gr.skip(), gr.skip(), gr.skip())
    if input_requirement(path, second_path, mode):
        return (True, gr.update(visible=True), None, None, None)
    if mode != 'Trộn âm thanh':
        path = path or second_path
    a, b, audio = prepared_audio(path, second_path, mode, ratio)
    identity = (path, second_path if mode == 'Trộn âm thanh' else None, mode, ratio)
    frames = saved['frames'] if saved and tuple(saved['identity']) == identity else {}
    return (True, gr.update(visible=True), *make_plots(a, b, audio, frames))

def heading(text):
    return f'<h3 class="section-heading">{text}</h3>'

def decision_scores(frame):
    """Weight by real duration so a tiny padded tail cannot erase a short event."""
    accepted = frame.loc[~frame.unknown] if 'unknown' in frame else frame
    if accepted.empty:
        return pd.Series(0.0, index=engine.CLASSES)
    weights = (accepted.end_s - accepted.start_s).clip(lower=0).to_numpy() if {'start_s', 'end_s'} <= set(accepted) else np.ones(len(accepted))
    if not weights.sum():
        weights = np.ones(len(accepted))
    return pd.Series({cls: float(np.average(accepted.get('label_score_' + cls, accepted[cls]), weights=weights)) for cls in engine.CLASSES})

def probability_html(frames):
    content = []
    prefix = 'prob-model-' + uuid.uuid4().hex[:10]
    selected = 'beats' if 'beats' in frames else next(iter(frames), None)
    for name, frame in frames.items():
        means = decision_scores(frame)
        bars = []
        for index in np.argsort(-means.to_numpy()):
            value = float(means.iloc[index]) * 100
            bars.append(f'<div class="prob-row"><span>{engine.VI[index]}</span><div class="prob-track"><i style="width:{value:.3f}%"></i></div><b>{value:.1f}%</b></div>')
        note = '<p class="verification-note">Độ tin cậy sau kiểm chứng trên các đoạn âm thanh được chấp nhận.</p>' if name == 'beats' else ''
        note = ''
        panel = f"""<section class="prob-model"><h4>{NAMES[name]}</h4>{note}{''.join(bars)}</section>"""
        if len(frames) == 1:
            content.append(panel)
        else:
            checked = 'checked' if name == selected else ''
            content.append(f'<input class="model-toggle" type="radio" name="{prefix}" id="{prefix}-{name}" {checked}><label class="model-label" for="{prefix}-{name}">{NAMES[name]}</label><div class="model-panel">{panel}</div>')
    return '<div class="model-switcher">' + ''.join(content) + '</div>'

def make_plots(a, b, audio, frames):
    signals = [('Âm thanh 1', a)]
    if b is not None:
        signals += [('Âm thanh 2', b), ('Âm thanh đã trộn', audio)]
    wave, axes = plt.subplots(len(signals), 1, figsize=(12, 2.2 * len(signals)), squeeze=False, constrained_layout=True)
    for ax, (title, signal) in zip(axes[:, 0], signals):
        step = max(1, len(signal) // 20000)
        ax.plot(np.arange(0, len(signal), step) / 16000, signal[::step], lw=0.7, color='#7c3aed')
        ax.set(title=f'{title} · {len(signal) / 16000:.2f}s', xlabel='Thời gian (giây)', ylabel='Biên độ')
        ax.grid(alpha=0.2, ls=':')
    mel = librosa.feature.melspectrogram(y=audio[:30 * 16000], sr=16000, n_mels=64, n_fft=1024, hop_length=256)
    spectrum, ax = plt.subplots(figsize=(12, 3), constrained_layout=True)
    image = ax.imshow(librosa.power_to_db(mel, ref=np.max), origin='lower', aspect='auto', extent=[0, min(30, len(audio) / 16000), 0, 64], cmap='magma')
    ax.set(title='Phổ năng lượng Mel (tối đa 30s)', xlabel='Thời gian (giây)', ylabel='Dải tần Mel')
    spectrum.colorbar(image, ax=ax, label='Năng lượng (dB)')
    scores, ax = plt.subplots(figsize=(12, 3.2), constrained_layout=True)
    if frames:
        palette = {'cnn4': '#3b82f6', 'beats': '#f59e0b'}
        for name, frame in frames.items():
            used_method = frame.method.iloc[0]
            thresh = float(frame.threshold.iloc[0])
            norm_scores = frame.ood_score / (thresh if thresh > 0 else 1.0)
            x_steps = [*frame.start_s, frame.end_s.iloc[-1]]
            y_steps = [*norm_scores, norm_scores.iloc[-1]]
            method_desc = METHOD_LABELS.get(used_method, used_method)
            model_name = frame.attrs.get('model_name', name)
            display_name = frame.attrs.get('display_name', NAMES.get(model_name, model_name))
            ax.step(x_steps, y_steps, where='post', label=f'{display_name} ({method_desc})', lw=2, color=palette.get(model_name, '#8b5cf6'))
        warning_only = any(('ood_warning_enabled' in frame and frame.ood_warning_enabled.any() for frame in frames.values()))
        ax.axhline(1.0, color='#ef4444', ls='--', lw=1.8, label='Ngưỡng cảnh báo OOD (không từ chối)' if warning_only else 'Ngưỡng OOD (≥ 1.0 là Ngoài phân phối)')
        ax.set(title='Điểm OOD chuẩn hóa theo ngưỡng', xlabel='Thời gian (giây)', ylabel='Điểm / Ngưỡng')
        ax.legend(loc='upper right')
        ax.grid(alpha=0.2, ls=':')
    else:
        ax.text(0.5, 0.5, 'Chưa có kết quả dự đoán', ha='center', va='center', transform=ax.transAxes)
        ax.set(xlabel='Thời gian (giây)', ylabel='Điểm / Ngưỡng')
        ax.grid(alpha=0.2, ls=':')
    for fig in (wave, spectrum, scores):
        plt.close(fig)
    return (wave, spectrum, scores)

def _run_configuration(path, second_path, mode, ratio, models, ood_method, normalize, window, calibrated, probability_threshold, rejection_threshold, device, history, checkpoint=None, clock=None, on_prediction=None, label_mode='Tự động'):
    if mode != 'Trộn âm thanh':
        path = path or second_path
    clock = clock or time.perf_counter
    started = clock()
    if checkpoint:
        checkpoint()
    if not models:
        raise gr.Error('Hãy chọn ít nhất một mô hình.')
    try:
        a, b, audio = prepared_audio(path, second_path, mode, ratio)
        rms = float(np.sqrt(np.mean(audio.astype('float64') ** 2)))
        if rms == 0 or rms < 1e-06:
            raise ValueError('Âm thanh im lặng hoặc quá nhỏ. Hãy chọn tệp rõ hơn.')
        frames = {}
        cards = []
        comparisons = []
        top3 = []
        top3_by_model = {}
        for name in models:
            if checkpoint:
                checkpoint()
            if name not in NAMES:
                raise ValueError('Mô hình chưa được hỗ trợ.')
            frame = engine.analyze(audio, name, method=ood_method, device=device, window_seconds=float(window), normalize=normalize, probability_threshold=float(probability_threshold), rejection_threshold=None if calibrated else float(rejection_threshold), **{'mixture': True} if b is not None and 0 < float(ratio) < 100 else {}, **{'checkpoint': checkpoint} if checkpoint else {}, **{'label_mode': label_mode})
            frames[name] = frame
            rejected = int(frame.unknown.sum())
            means = decision_scores(frame).to_numpy()
            best = np.argsort(-means, kind='stable')[:3]
            top3_by_model[name] = [{'label': engine.VI[i], 'probability': float(means[i])} for i in best]
            top3.append(f'{NAMES[name]}: ' + ' · '.join((f'{engine.VI[i]} {means[i] * 100:.1f}%' for i in best)))
            accepted = frame.loc[~frame.unknown]
            label_scores = accepted[engine.CLASSES].copy()
            for cls in engine.CLASSES:
                if 'label_score_' + cls in accepted:
                    label_scores[cls] = accepted['label_score_' + cls]
            accepted_means = decision_scores(frame).to_numpy() if len(accepted) else None
            indices = (np.flatnonzero(accepted_means > float(probability_threshold)) if name == 'beats' else [int(accepted_means.argmax())] if accepted_means.max() > float(probability_threshold) else []) if len(accepted) else []
            if name == 'beats' and len(accepted):
                indices = engine.selected_beats(accepted, label_mode)
            if name in engine.MULTI_CNN_PROFILES and len(accepted):
                from .multi_cnn_runtime import selected
                indices = selected(accepted, engine.CLASSES, label_mode)
            qualified = ' · '.join((engine.VI[i] for i in indices))
            recovered = int(frame.engine_recovered.sum()) if 'engine_recovered' in frame else 0
            if recovered and 3 not in indices:
                qualified += ' · ' if qualified else ''
                qualified += 'Động cơ chạy không tải'
            if 'support_class' in accepted:
                for cls in accepted.support_class.dropna().unique():
                    if engine.CLASSES.index(cls) not in indices:
                        qualified += (' · ' if qualified else '') + engine.VI[engine.CLASSES.index(cls)]
            if rejected == len(frame):
                label, badge = ('Ngoài phân phối', 'Ngoài phân phối')
            elif qualified:
                label = qualified
                badge = 'Có đoạn ngoài phân phối' if rejected else 'Trong phân phối'
            else:
                label = 'Chưa đủ độ tin cậy'
                badge = 'Có đoạn ngoài phân phối' if rejected else 'Cần kiểm tra thêm'
            status = f'{rejected}/{len(frame)} đoạn ngoài phân phối'
            ood_disabled = 'ood_enabled' in frame and (not frame.ood_enabled.any())
            if ood_disabled:
                badge = 'OOD tạm tắt'
                status = 'OOD tạm tắt · Phân loại theo ngưỡng xác suất nhãn'
                status = ''
                badge = '7 lớp đã biết'
            if 'ood_warning_enabled' in frame and frame.ood_warning_enabled.any():
                count = int(frame.ood_warning.sum())
                if count:
                    label = 'Có dấu hiệu âm ngoài 7 lớp'
                    status = f'OOD thử nghiệm: {count}/{len(frame)} cửa sổ được cảnh báo. Không xác định được loại âm lạ cụ thể.'
                    if qualified:
                        status += f' Dự đoán trong 7 lớp (chưa xác nhận): {qualified}.'
                    status += ' Chưa xác nhận khả năng phân biệt âm lạ riêng với âm lạ chồng lên âm đã biết.'
                else:
                    status = 'OOD thử nghiệm: chưa phát hiện dấu hiệu rõ của âm ngoài 7 lớp; không bảo đảm toàn bộ âm thuộc bộ lớp.'
                badge = 'Cảnh báo âm ngoài 7 lớp' if count else 'OOD không cảnh báo'
                status = ''
            cards.append(f'<div class="model-result"><div class="model-name">{NAMES[name]}</div><h2>{html.escape(label)}</h2><p class="result-status">{html.escape(status)}</p></div>')
            used_method = frame.method.iloc[0]
            comparisons.append({'Mô hình': NAMES[name], 'Kết quả': label, 'Đánh giá': badge, 'Phương pháp OOD': METHOD_LABELS.get(used_method, used_method), 'Điểm OOD TB': round(float(frame.ood_score.mean()), 4), 'Ngưỡng từ chối': 'Không từ chối' if 'ood_warning_enabled' in frame and frame.ood_warning_enabled.any() else round(float(frame.threshold.iloc[0]), 4), 'Cửa sổ cảnh báo OOD': int(frame.ood_warning.sum()) if 'ood_warning' in frame else 0, 'Đoạn ngoài phân phối': f'{rejected}/{len(frame)}'})
            if on_prediction:
                if checkpoint:
                    checkpoint()
                on_prediction('<div class="results-grid">' + ''.join(cards) + '</div>', probability_html(frames))
        joined = pd.concat(frames.values(), ignore_index=True)
        joined['model'] = joined.model.map(NAMES)
        joined['unknown'] = joined.unknown.map({True: 'Có', False: 'Không'})
        joined['method'] = joined.method.map(lambda m: METHOD_LABELS.get(m, m))
        columns = {'start_s': 'Bắt đầu (s)', 'end_s': 'Kết thúc (s)', 'model': 'Mô hình', 'method': 'Phương pháp OOD', 'prediction': 'Kết quả', 'unknown': 'Ngoài phân phối', 'ood_score': 'Điểm OOD', 'threshold': 'Ngưỡng', 'known_candidates': 'Nhãn ứng viên', 'known_confidence': 'Xác suất cao nhất'}
        joined = joined.rename(columns={**columns, **dict(zip(engine.CLASSES, engine.VI))})
        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=OUTPUT_DIR, suffix='.csv', delete=False) as stream:
            csv_path = stream.name
        joined.to_csv(csv_path, index=False, encoding='utf-8-sig')
        now = datetime.now(timezone(timedelta(hours=7)))
        entry = {'id': Path(csv_path).stem, 'time': now.strftime('%d/%m/%Y %H:%M:%S'), 'created_at': now.isoformat(), 'mode': mode, 'models': ' + '.join((NAMES[name] for name in models)), 'beats_profile': dict(engine.BEATS_PROFILE) if 'beats' in models else None, 'result': ' | '.join((f"{row['Mô hình']}: {row['Kết quả']}" for row in comparisons)), 'normalize': 'Có' if normalize else 'Không', 'window': float(window), 'probability_threshold': float(probability_threshold), 'rejection_threshold': ' · '.join((f'{NAMES[name]} ({METHOD_LABELS.get(frame.method.iloc[0], frame.method.iloc[0])}): {float(frame.threshold.iloc[0]):.6g}' for name, frame in frames.items())), 'ratio': f'{float(ratio):g}% / {100 - float(ratio):g}%' if b is not None else 'Không trộn', 'audio_path': save_playback(audio, [path, second_path] if b is not None else [path]), 'calibrated': bool(calibrated), 'source_1': Path(path).name, 'source_2': Path(second_path).name if b is not None else '', 'top3': '\n'.join(top3), 'top3_by_model': top3_by_model, 'result_rule_version': 'v11_attention_decoder_duration_logits_v1' if engine.BEATS_PROFILE.get('max_labels', 2) == 3 else 'v9_attention_decoder_duration_logits_v1', 'label_mode': label_mode, 'mix_policy': audio_policy.POLICY, 'audio_support_artifacts': {name: sorted(set(frame.support_artifact.dropna())) for name, frame in frames.items() if 'support_artifact' in frame}, 'engine_recovery_artifacts': {name: sorted(set(frame.engine_recovery_artifact.dropna())) for name, frame in frames.items() if 'engine_recovery_artifact' in frame}, 'drilling_verifiers': {name: sorted(set(frame.drilling_verifier_sha256.dropna())) for name, frame in frames.items() if 'drilling_verifier_sha256' in frame}, 'class_verifiers': {name: sorted(set(frame.class_verifier_artifacts.dropna())) for name, frame in frames.items() if 'class_verifier_artifacts' in frame}}
        entry['mixed_filename'] = Path(entry['audio_path']).name if b is not None else ''
        entry['audio_filename'] = entry['mixed_filename'] if b is not None else Path(path).name
        entry['processing_seconds'] = round(clock() - started, 3)
        if checkpoint:
            checkpoint()
        history_store().add(entry)
        history = history_store().load()
        saved = {'identity': (path, second_path if mode == 'Trộn âm thanh' else None, mode, ratio), 'frames': frames}
        return ('<div class="results-grid">' + ''.join(cards) + '</div>', probability_html(frames), pd.DataFrame(comparisons), joined, csv_path, gr.skip(), None, None, None, history, history_rows(history), '', saved, gr.update(choices=history_choices(history), value=entry['id']), entry['audio_path'])
    except JobCancelled:
        raise
    except gr.Error:
        raise
    except Exception as exc:
        raise gr.Error(f'Không phân tích được âm thanh: {exc}') from exc

def export_history(history):
    if not history:
        raise gr.Error('Chưa có lịch sử để tải xuống.')
    folder = OUTPUT_DIR / 'lich_su'
    folder.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=folder, suffix='.csv', prefix='lich_su_du_doan_', delete=False) as stream:
        target = stream.name
    table = pd.DataFrame(history_rows(history), columns=HISTORY_HEADERS)
    table['Tệp âm thanh'] = [Path(entry['audio_path']).name for entry in history]
    table['Tệp 1'] = [entry.get('source_1', '') for entry in history]
    table['Tệp 2'] = [entry.get('source_2', '') for entry in history]
    table.to_csv(target, index=False, encoding='utf-8-sig')
    return target

def run_dashboard(path, second_path, mode, ratio, models, ood_method, normalize, window, calibrated, probability_threshold, rejection_threshold, device, history, label_mode='Tự động', checkpoint=None, clock=None, on_prediction=None):
    normalize, window = ([True], [4])
    normalizations = list(dict.fromkeys(normalize if isinstance(normalize, (list, tuple)) else [normalize]))
    windows = list(dict.fromkeys(window if isinstance(window, (list, tuple)) else [window]))
    if not normalizations or not windows:
        raise gr.Error('Hãy chọn ít nhất một kiểu chuẩn hóa và một cửa sổ phân tích.')
    if any((value not in (True, False) for value in normalizations)) or any((value not in (2, 4) for value in windows)):
        raise gr.Error('Cấu hình phân tích không hợp lệ.')
    variants = [(norm, seconds) for norm in normalizations for seconds in windows]
    if len(variants) == 1:
        norm, seconds = variants[0]
        return _run_configuration(path, second_path, mode, ratio, models, ood_method, norm, seconds, calibrated, probability_threshold, rejection_threshold, device, history, checkpoint, clock, on_prediction, label_mode)
    result_blocks, probability_blocks, comparisons, details = ([], [], [], [])
    combined_frames = {}
    for norm, seconds in variants:
        title = f"{('Có chuẩn hóa' if norm else 'Không chuẩn hóa')} · {seconds:g} giây"
        caption = f'<h3 class="variant-heading">{title}</h3>'
        publish = (lambda result, probs: on_prediction(caption + result, caption + probs)) if on_prediction else None
        output = _run_configuration(path, second_path, mode, ratio, models, ood_method, norm, seconds, calibrated, probability_threshold, rejection_threshold, device, history, checkpoint, clock, publish, label_mode)
        history = output[9]
        result_blocks.append(caption + output[0])
        index = len(probability_blocks)
        checked = 'checked' if index == 0 else ''
        probability_blocks.append(f'<input class="case-toggle" type="radio" name="probability-case" id="prob-case-{index}" {checked}><label class="case-label" for="prob-case-{index}">{title}</label><div class="case-panel">{output[1]}</div>')
        comparisons.append(output[2].assign(**{'Chuẩn hóa trước phổ': 'Có' if norm else 'Không', 'Cửa sổ (giây)': seconds}))
        details.append(output[3].assign(**{'Chuẩn hóa trước phổ': 'Có' if norm else 'Không', 'Cửa sổ (giây)': seconds}))
        for name, frame in output[12]['frames'].items():
            frame.attrs.update(model_name=name, display_name=f'{NAMES[name]} · {title}')
            combined_frames[f'{name}_{norm}_{seconds}'] = frame
    joined = pd.concat(details, ignore_index=True)
    with tempfile.NamedTemporaryFile(dir=OUTPUT_DIR, suffix='.csv', delete=False) as stream:
        csv_path = stream.name
    joined.to_csv(csv_path, index=False, encoding='utf-8-sig')
    saved = {**output[12], 'frames': combined_frames}
    return (''.join(result_blocks), '<div class="probability-switcher">' + ''.join(probability_blocks) + '</div>', pd.concat(comparisons, ignore_index=True), joined, csv_path, gr.skip(), None, None, None, history, history_rows(history), '', saved, gr.update(choices=history_choices(history), value=history[0]['id']), history[0]['audio_path'])

def session_key(request):
    return request.session_hash if request and request.session_hash else 'local'

def begin_prediction(request: gr.Request):
    PREP_JOBS.cancel(session_key(request))
    JOBS.cancel(session_key(request))
    return ('Đang xử lý…', gr.update(interactive=False))

def invalidate_prediction(request: gr.Request):
    """A displayed prediction belongs to its previous inputs and settings only."""
    key = session_key(request)
    PREP_JOBS.cancel(key)
    JOBS.cancel(key)
    return (EMPTY_RESULT, EMPTY_PROBABILITIES, None, [], None, None, None, None, None, '', 'Đầu vào hoặc cài đặt đã thay đổi. Bấm Phân tích phân loại để chạy lại.', gr.update(interactive=True), False, gr.update(visible=False))

def prime_inputs(path, second_path, mode, ratio, models, normalize, window, request: gr.Request):
    """Populate the exact inference cache while the user selects inputs; no history."""
    key = session_key(request)
    PREP_JOBS.cancel(key)
    if input_requirement(path, second_path, mode) or not models:
        return
    job = PREP_JOBS.start(key)

    def work():
        try:
            _, _, audio = prepared_audio(path, second_path, mode, ratio)
            for norm in normalize or []:
                for seconds in window or []:
                    for name in models:
                        engine.prime_audio(audio, name, bool(norm), float(seconds), job.checkpoint)
        except JobCancelled:
            pass
        except Exception:
            pass
        finally:
            PREP_JOBS.finish(key, job)
    threading.Thread(target=work, daemon=True, name='audio-cache-preparation').start()

def run_controlled(path, second_path, mode, ratio, models, ood_method, normalize, window, calibrated, probability_threshold, rejection_threshold, device, history, request: gr.Request):
    key = session_key(request)
    job = JOBS.start(key)
    try:
        output = run_dashboard(path, second_path, mode, ratio, models, ood_method, normalize, window, calibrated, probability_threshold, rejection_threshold, device, history, checkpoint=job.checkpoint, clock=job.clock)
        job.checkpoint()
        if not JOBS.current(key, job):
            return tuple((gr.skip() for _ in range(16)))
        return (*output, 'Hoàn tất.')
    except JobCancelled:
        if not JOBS.current(key, job):
            return tuple((gr.skip() for _ in range(16)))
        return (*[gr.skip() for _ in range(15)], 'Đã dừng lượt xử lý cũ.')
    finally:
        JOBS.finish(key, job)

def run_streamed(path, second_path, mode, ratio, models, ood_method, normalize, window, calibrated, probability_threshold, rejection_threshold, device, history, label_mode, request: gr.Request):
    """Bounded inference in an isolated, restartable process."""
    from .inference_worker import WORKER
    message = input_requirement(path, second_path, mode)
    if message:
        yield (*[gr.skip() for _ in range(15)], message)
        return
    key = session_key(request)
    job = JOBS.start(key)
    arguments = (path, second_path, mode, ratio, models, ood_method, normalize, window, calibrated, probability_threshold, rejection_threshold, device, history, label_mode)
    try:
        for kind, payload in WORKER.execute('predict', arguments, cancelled=lambda: job.cancelled):
            if not JOBS.current(key, job):
                return
            if kind == 'done':
                yield (*payload, 'Hoàn tất.')
            else:
                result, probabilities = payload
                yield (result, probabilities, *[gr.skip() for _ in range(13)], 'Đang hoàn tất kết quả…')
    except InterruptedError:
        return
    except Exception as exc:
        if JOBS.current(key, job):
            yield (*[gr.skip() for _ in range(15)], f'Lỗi: {exc}')
    finally:
        job.cancel()
        JOBS.finish(key, job)

def initialize_models(models):
    from .inference_worker import WORKER
    yield 'Đang khởi tạo mô hình…'
    if not models:
        yield 'Chưa chọn mô hình.'
        return
    try:
        device = 'cpu'
        for kind, payload in WORKER.execute('initialize', models):
            if kind == 'done':
                device = payload
        yield ('Sẵn sàng · BEATs dùng GPU.' if 'beats' in models and device in ('cuda', 'directml') else 'Sẵn sàng.')
    except Exception as exc:
        yield f'Không thể khởi tạo: {exc}. Có thể bấm Phân tích để thử lại.'

def reset_inputs(request: gr.Request):
    PREP_JOBS.cancel(session_key(request))
    JOBS.cancel(session_key(request))
    return (None, None, 'Chưa chọn tệp', 'Chưa chọn tệp', None, EMPTY_RESULT, EMPTY_PROBABILITIES, None, [], None, None, None, None, None, '', '', False, gr.update(visible=False), '', '', '', 'Chưa có âm thanh trộn', gr.update(interactive=True))

def analyze_realtime(chunk, models, threshold, buffer=None):
    """Use the already warmed isolated worker, without holding the file queue."""
    from .inference_worker import WORKER
    if chunk is not None:
        rate, samples = chunk
        if buffer is not None and buffer[0] == rate:
            samples = np.concatenate([buffer[1], samples], axis=0)
        chunk = (rate, samples[-int(rate * 4):])
        buffer = chunk
    try:
        for kind, result in WORKER.execute('realtime', (chunk, models, threshold), timeout=45):
            if kind == 'done':
                return (*result, buffer)
    except RuntimeError as exc:
        return (f'Đang chờ mô hình: {exc}', gr.skip(), buffer)
    except Exception as exc:
        return (f'Không thể nhận diện real time: {exc}', gr.skip(), buffer)

def classify_realtime(chunk, models, threshold):
    """Classify one bounded microphone chunk without adding prediction history."""
    if chunk is None:
        return ('Đang chờ micro…', gr.skip())
    if not models:
        return ('Hãy chọn ít nhất một mô hình.', gr.skip())
    rate, samples = chunk
    samples = np.asarray(samples)
    if np.issubdtype(samples.dtype, np.integer):
        audio = samples.astype(np.float32) / max(abs(np.iinfo(samples.dtype).min), np.iinfo(samples.dtype).max)
    else:
        audio = samples.astype(np.float32)
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    audio = audio[-int(rate * 4):]
    if not audio.size or not np.isfinite(audio).all():
        return ('Đang chờ âm thanh…', gr.skip())
    if np.sqrt(np.mean(audio ** 2)) < 1e-06:
        return ('Micro đang im lặng.', EMPTY_PROBABILITIES)
    if rate != 16000:
        audio = librosa.resample(audio, orig_sr=rate, target_sr=16000)
    audio = audio_policy.single(audio)
    try:
        frames = {name: engine.analyze(audio, name, device=engine.automatic_device(), window_seconds=2.0, probability_threshold=float(threshold)) for name in models}
        labels = []
        for name, frame in frames.items():
            accepted = frame.loc[~frame.unknown]
            if accepted.empty:
                label = 'Ngoài phân phối'
            else:
                scores = decision_scores(frame).to_numpy()
                selected = np.flatnonzero(scores > float(threshold))
                if name == 'beats':
                    selected = engine.selected_beats(accepted)
                if name in engine.MULTI_CNN_PROFILES:
                    from .multi_cnn_runtime import selected as multi_selected
                    selected = multi_selected(accepted, engine.CLASSES)
                label = True
                if 'engine_recovered' in accepted and accepted.engine_recovered.any() and (3 not in selected):
                    label = (' · '.join((engine.VI[i] for i in selected)) + ' · ' if len(selected) else '') + 'Động cơ chạy không tải'
                if 'support_class' in accepted:
                    additions = [engine.VI[engine.CLASSES.index(cls)] for cls in accepted.support_class.dropna().unique() if engine.CLASSES.index(cls) not in selected]
                    if additions:
                        label = (' · '.join((engine.VI[i] for i in selected)) + ' · ' if len(selected) else '') + ' · '.join(additions)
            labels.append(f'{NAMES[name]}: {label}')
        return (' · '.join(labels), probability_html(frames))
    except Exception as exc:
        return (f'Không thể nhận diện real time: {exc}', gr.skip())

def _source_stamp(path):
    if not path:
        return None
    audio = read_cached_audio(path)
    return [hashlib.sha256(audio.tobytes()).hexdigest(), len(audio)]

def preview_with_third(first, second, third, target, ratio):
    if target not in ('File 1', 'File 2'):
        raise gr.Error('Chọn File 1 hoặc File 2 để trộn thử.')
    source = first if target == 'File 1' else second
    if not source or not third:
        raise gr.Error('Chọn file đích và tải âm thử 3 trước.')
    mixed = engine.mix_by_ratio(read_cached_audio(source), read_cached_audio(third), ratio)
    output = save_playback(mixed, [source, third])
    snapshot = dict(target=target, source=_source_stamp(source), third=_source_stamp(third), ratio=float(ratio), output=output)
    return (output, snapshot)

def apply_third_preview(snapshot, first, second, third, target, ratio):
    if not snapshot:
        raise gr.Error('Bấm Trộn với âm thử 3 và nghe thử trước khi áp dụng.')
    source = first if target == 'File 1' else second
    if snapshot['target'] != target or snapshot['source'] != _source_stamp(source) or snapshot['third'] != _source_stamp(third) or (snapshot['ratio'] != float(ratio)):
        raise gr.Error('Nguồn hoặc tỷ lệ đã thay đổi. Hãy trộn thử lại trước khi áp dụng.')
    path = snapshot['output']
    if not Path(path).is_file():
        raise gr.Error('Bản trộn thử không còn tồn tại. Hãy tạo lại.')
    return (path, gr.skip(), None) if target == 'File 1' else (gr.skip(), path, None)

def preview_custom_mix(first, second, third, left, right, ratio, previous=None):
    sources = {'File 1': first, 'File 2': second, 'Âm thử 3': third}
    stamps = [_source_stamp(p) for p in (first, second, third)]
    if left == right:
        raise gr.Error('Chọn hai nguồn khác nhau để trộn.')

    def resolve(name):
        if name == 'Kết quả bước 1':
            if not previous or previous['inputs'] != stamps or (not Path(previous['output']).is_file()):
                raise gr.Error('Tạo lại kết quả bước 1 trước khi dùng ở bước 2.')
            return (previous['output'], previous['expression'])
        path = sources.get(name)
        if not path:
            raise gr.Error(f'Chưa tải nguồn {name}.')
        return (path, name)
    a, expression_a = resolve(left)
    b, expression_b = resolve(right)
    result = engine.mix_by_ratio(read_cached_audio(a), read_cached_audio(b), ratio)
    expression = f'({expression_a} × {float(ratio):g}% + {expression_b} × {100 - float(ratio):g}%)'
    output = save_playback(result, ['tron_tuy_chinh'])
    snapshot = dict(inputs=stamps, left=left, right=right, ratio=float(ratio), expression=expression, output=output)
    return (output, snapshot, f'**Thứ tự trộn:** {expression}\n\nXử lý: {audio_policy.TITLE}. Mỗi bước cân RMS hai đầu vào; cụm đã trộn được tính là một đầu vào khi trộn tiếp.')

def apply_custom_mix(snapshot, first, second, third, left, right, ratio, target):
    if target not in ('File 1', 'File 2'):
        raise gr.Error('Chọn File 1 hoặc File 2 để nhận kết quả.')
    if not snapshot or snapshot['inputs'] != [_source_stamp(p) for p in (first, second, third)] or snapshot['left'] != left or (snapshot['right'] != right) or (snapshot['ratio'] != float(ratio)) or (not Path(snapshot['output']).is_file()):
        raise gr.Error('Bản trộn thử đã cũ hoặc chưa có. Tạo lại trước khi áp dụng.')
    return (snapshot['output'], gr.skip()) if target == 'File 1' else (gr.skip(), snapshot['output'])

def inspect_source_local(path, label_mode):
    if not path:
        raise ValueError('Chưa chọn file để kiểm tra.')
    frame = engine.analyze(audio_policy.single(read_cached_audio(path)), 'beats', device=engine.automatic_device(), label_mode=label_mode)
    chosen = engine.selected_beats(frame, label_mode)
    scores = decision_scores(frame)
    names = ' · '.join((f'{engine.VI[i]} ({scores.iloc[i] * 100:.1f}%)' for i in chosen))
    return f"**{names}**\n\n{engine.BEATS_PROFILE['name']} · {label_mode} · {len(frame)} cửa sổ 4 giây. Độ tin cậy không phải xác suất đúng đủ nhãn."

def inspect_source(path, label_mode):
    if not path:
        raise gr.Error('Chưa chọn file để kiểm tra.')
    from .inference_worker import WORKER
    for kind, payload in WORKER.execute('source_preview', (path, label_mode)):
        if kind == 'done':
            return payload

def build_app():
    from .ood_layout import create_app
    return create_app()
