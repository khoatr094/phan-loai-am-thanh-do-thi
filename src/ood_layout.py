"""Source audio on the left, mixed playback beside recognition on the right."""
import gradio as gr
from . import ood_dashboard_ui as ui
from . import ood_engine as engine
from . import app_audio_policy as audio_policy

def create_app():
    status = engine.availability()
    ready = status.loc[status.ready, 'model'].tolist()
    defaults = ['beats'] if 'beats' in ready else ready[:1]
    css = (engine.ROOT / 'src/ood_dashboard.css').read_text(encoding='utf-8')
    js = (engine.ROOT / 'src/ood_dashboard.js').read_text(encoding='utf-8')
    audio_options = gr.WaveformOptions(show_recording_waveform=False)
    label_modes = ['Tự động'] + [f'Biết có {k} lớp' for k in range(1, engine.BEATS_PROFILE.get('max_labels', 2) + 1)]
    with gr.Blocks(title='Phân loại âm thanh đô thị' if audio_policy.POLICY == 'original' else f'BEATs · {audio_policy.TITLE}', theme=gr.themes.Soft(primary_hue='purple', font=['Times New Roman', 'serif'], font_mono=['Times New Roman', 'serif']), css=css, js=js, analytics_enabled=False) as app:
        state = gr.State([])
        analyses_open = gr.State(False)
        analysis_data = gr.State(None)
        with gr.Row(elem_id='dashboard-banner'):
            gr.HTML('<div class="brand"><h1>Phân loại âm thanh đô thị</h1></div>')
            with gr.Row(elem_id='banner-controls'):
                analysis_button = gr.Button('▥', size='sm', elem_id='analysis-toggle')
                theme_button = gr.Button('🌙', size='sm', elem_id='theme-toggle')
        with gr.Column(visible=False, elem_id='banner-analysis') as analyses:
            with gr.Tabs():
                with gr.Tab('Dạng sóng'):
                    waves = gr.Plot(show_label=False)
                with gr.Tab('Phổ năng lượng'):
                    spectrum = gr.Plot(show_label=False)
                with gr.Tab('Đồ thị từ chối'):
                    scores = gr.Plot(show_label=False)
        with gr.Row(elem_id='dashboard-main'):
            with gr.Column(scale=3, min_width=270, elem_id='audio-column'):
                with gr.Group(elem_id='source-panel', elem_classes='dashboard-card'):
                    audio = gr.Audio(sources=['upload', 'microphone'], type='filepath', label='Tệp âm thanh 1', waveform_options=audio_options, elem_id='audio-one')
                    filename_one = gr.Textbox(label='Tên tệp 1', show_label=False, value='Chưa chọn tệp', interactive=False, lines=1, max_lines=1, elem_id='filename-one')
                    waveform_one = gr.HTML('', elem_id='waveform-one')
                    with gr.Group(elem_id='audio-one-replace', elem_classes='audio-replace-input'):
                        replace_one = gr.UploadButton('Chọn tệp âm thanh 1', file_types=['audio'], type='filepath')
                    second = gr.Audio(sources=['upload', 'microphone'], type='filepath', label='Tệp âm thanh 2', waveform_options=audio_options, elem_id='audio-two')
                    filename_two = gr.Textbox(label='Tên tệp 2', show_label=False, value='Chưa chọn tệp', interactive=False, lines=1, max_lines=1, elem_id='filename-two')
                    waveform_two = gr.HTML('', elem_id='waveform-two')
                    with gr.Group(elem_id='audio-two-replace', elem_classes='audio-replace-input'):
                        replace_two = gr.UploadButton('Chọn tệp âm thanh 2', file_types=['audio'], type='filepath')
                    mode = gr.Radio(['Âm thanh đơn', 'Trộn âm thanh'], value='Trộn âm thanh', label='Chế độ kiểm tra', elem_id='audio-mode')
                    with gr.Column(visible=True, elem_id='mixing-panel') as mixing:
                        ratio = gr.Slider(0, 100, value=50, step=1, label='Tỷ lệ âm thanh 1 (%)')
                        mix_preview_button = gr.Button('Trộn thử / nghe trước')
                    label_mode = gr.Radio(label_modes, value='Tự động', label='Số lớp trong kết quả cuối', elem_id='v9-label-mode')
                    gr.Markdown('Chọn **Biết có 1/2/3 lớp** chỉ khi bạn biết số lớp khác nhau trong âm thanh. **Tự động** để mô hình tự quyết định.')
                with gr.Group(elem_id='third-left', elem_classes='dashboard-card'):
                    third = gr.Audio(sources=['upload', 'microphone'], type='filepath', label='Âm thanh 3', elem_id='audio-trial-three')
                    third_target = gr.Radio([('Âm 1 + 3', 'File 1'), ('Âm 2 + 3', 'File 2')], value='File 1', label='Chọn cụm trộn với âm 3', elem_id='trial-three-target')
                    third_ratio = gr.Slider(0, 100, value=50, step=1, label='Tỷ lệ âm 1 hoặc 2 (%) — còn lại là âm 3')
                    third_preview = gr.Audio(label='Nghe riêng cụm 1+3 / 2+3', interactive=False, show_download_button=True, elem_id='third-pair-preview')
                    third_description = gr.Markdown('Chưa có cụm trộn với âm 3.')
                    third_sources = gr.State(None)
                realtime_toggle = gr.Button('Real time', elem_id='realtime-toggle', elem_classes='realtime-toggle-proxy')
                with gr.Column(visible=False, elem_id='realtime-panel') as realtime_panel:
                    gr.Markdown('**Nhận diện real time** · Bấm micro để bắt đầu. Kết quả cập nhật theo đoạn 2 giây, tùy tốc độ mô hình.')
                    realtime_audio = gr.Audio(sources=['microphone'], type='numpy', streaming=True, label='Micro real time', elem_id='realtime-audio')
                    realtime_status = gr.Markdown('Sẵn sàng.', elem_id='realtime-status')
                    realtime_result = gr.HTML(ui.EMPTY_PROBABILITIES, elem_id='realtime-result')
            with gr.Column(scale=7, min_width=600, elem_id='recognition-column'):
                with gr.Group(elem_id='mixed-playback', elem_classes='dashboard-card'):
                    preview = gr.Audio(label='Âm thanh trộn cuối', interactive=False, show_download_button=True, waveform_options=audio_options, elem_id='preview-audio')
                    filename_mixed = gr.Textbox(label='Tên tệp trộn', show_label=False, value='Chưa có âm thanh trộn', interactive=False, lines=1, max_lines=1, elem_id='filename-mixed')
                    waveform_mixed = gr.HTML('', elem_id='waveform-mixed')
                with gr.Group(elem_classes='dashboard-card', elem_id='recognition-card'):
                    gr.HTML(ui.heading('Kết quả phân loại'))
                    with gr.Column(elem_id='recognition-content'):
                        with gr.Column(elem_id='recognition-results'):
                            result = gr.HTML(ui.EMPTY_RESULT, elem_id='result-panel')
                comparison = gr.State(None)
                detail = gr.Markdown(visible=False)
                with gr.Row(elem_id='model-actions'):
                    with gr.Column(scale=5, min_width=220):
                        models = gr.CheckboxGroup([(ui.NAMES[name], name) for name in ready], value=defaults, label='Mô hình')
                        if 'rescnn' not in ready:
                            gr.Checkbox(False, label='ResCNN — chưa có kết quả mới', interactive=False, elem_id='rescnn-model-unavailable')
                    with gr.Column(scale=4, min_width=220):
                        run = gr.Button('▶ Phân tích phân loại', variant='primary', elem_id='predict-button', interactive=bool(ready))
                    with gr.Column(scale=1, min_width=90):
                        reset = gr.Button('Đặt lại', elem_id='reset-button')
                progress = gr.Markdown('', elem_id='processing-status')
                with gr.Row(elem_id='probability-audio-row'):
                    with gr.Column(scale=1, min_width=250, elem_id='probability-values'):
                        with gr.Group(elem_classes='dashboard-card', elem_id='probabilities-card'):
                            gr.HTML(ui.heading('Độ tin cậy phân loại · đầy đủ 7 lớp'))
                            probabilities = gr.HTML(ui.EMPTY_PROBABILITIES, elem_id='probabilities-panel')
        with gr.Accordion('⚙ Tùy chỉnh', open=False, elem_id='options-banner'):
            from . import ood_detector
            try:
                ood_ready = engine.BEATS_PROFILE.get('max_labels') == 3 and ood_detector.active() is not None
            except ValueError:
                ood_ready = False
            ood_warning_toggle = gr.Checkbox(ood_ready, label='Cảnh báo âm ngoài 7 lớp · OOD BEATs thử nghiệm', interactive=ood_ready, visible=engine.BEATS_PROFILE.get('max_labels') == 3, elem_id='v11-ood-warning')
            gr.Markdown('OOD chỉ cảnh báo, không xóa nhãn phân loại. Chưa xác nhận khả năng phát hiện tiếng lạ trong hỗn hợp known+unknown.' if ood_ready else 'OOD BEATs chưa sẵn sàng: chỉ bật khi bộ dò khớp checkpoint và đã qua đánh giá riêng.')
            with gr.Accordion('Kiểm tra File 1 / File 2 trước khi trộn', open=False):
                source_count_one = gr.Radio(label_modes, value='Tự động', label='Số lớp của File 1')
                check_one = gr.Button('Kiểm tra File 1')
                source_result_one = gr.Markdown('Chưa kiểm tra File 1.')
                source_count_two = gr.Radio(label_modes, value='Tự động', label='Số lớp của File 2')
                check_two = gr.Button('Kiểm tra File 2')
                source_result_two = gr.Markdown('Chưa kiểm tra File 2.')
            gr.Markdown(f"{engine.BEATS_PROFILE['name']} hỗ trợ tối đa {engine.BEATS_PROFILE.get('max_labels', 2)} lớp khác nhau trong mỗi cửa sổ 4 giây. Chế độ tự động có thể đoán thừa hoặc thiếu.")
            normalize = gr.CheckboxGroup([('Chuẩn hóa log-mel theo checkpoint', True)], value=[True], label='Đặc trưng mô hình', interactive=False)
            window = gr.CheckboxGroup([('4 giây', 4)], value=[4], label='Cửa sổ phân tích', interactive=False)
            prob_threshold = gr.Slider(0, 1, value=0.5, step=0.01, label='Ngưỡng riêng từng lớp đã chốt trong checkpoint', interactive=False)
            calibrated = gr.Checkbox(True, label='Dùng ngưỡng từ chối đã hiệu chỉnh', visible=False, interactive=False)
            with gr.Column(visible=False) as custom:
                reject_threshold = gr.Slider(0, 1, value=0.3, step=0.01, label='Ngưỡng từ chối thủ công')
            ood_method = gr.State('ood_warning' if ood_ready else 'optimal')
            device = gr.State('auto')
        with gr.Accordion('Lịch sử dự đoán', open=False, elem_id='prediction-history'):
            with gr.Row():
                history_selection = gr.Dropdown(choices=[], label='Chọn lần dự đoán để nghe lại', interactive=True)
                history_audio = gr.Audio(label='Nghe lại hoặc tải âm thanh đã dự đoán', interactive=False, show_download_button=True, waveform_options=audio_options)
            history_table = gr.Dataframe(headers=ui.HISTORY_HEADERS, interactive=False, wrap=True, datatype=['str'] * 6 + ['number', 'number', 'str', 'str', 'number', 'str'], column_widths=[155, 115, 130, 520, 340, 125, 105, 140, 360, 115, 130, 360], elem_id='history-table')
            history_export_button = gr.Button('Tải lịch sử CSV', size='sm', elem_id='history-export-button')
            history_export = gr.File(label='Tệp lịch sử', interactive=False)
            clear = gr.Button('Xóa lịch sử', size='sm')
        with gr.Accordion('Bảng phân tích chi tiết và tải xuống', open=False, elem_id='classification-details'):
            table = gr.Dataframe(label='Phân tích từng đoạn', interactive=False, wrap=True)
            csv = gr.File(label='Tải CSV', interactive=False)
        with gr.Accordion('Tình trạng mô hình', open=False):
            display = status.assign(model=status.model.map(ui.NAMES)).rename(columns={'model': 'Mô hình', 'status': 'Tình trạng'})
            gr.Dataframe(display[['Mô hình', 'Tình trạng']], interactive=False)
        with gr.Group(elem_id='keyboard-shortcuts'):
            gr.Markdown('Giữ **Ctrl + Alt** rồi nhấn phím bên dưới (không xóa lịch sử khi đặt lại âm thanh).\n\n| Phím | Chức năng |\n|---|---|\n| Enter | Phân tích phân loại |\n| M | Chọn âm thanh đơn |\n| T | Chọn trộn âm thanh |\n| - / = | Đặt lại âm thanh 1 / 2 |\n| 0 | Đặt lại tất cả âm thanh và kết quả |\n| U / I | Mở cửa sổ chọn tệp từ máy cho âm thanh 1 / 2 |\n| H | Mở/đóng lịch sử dự đoán |\n| S | Xuất lịch sử CSV |\n| A | Mở/đóng biểu đồ phân tích |\n| L | Mở/đóng bảng phân tích chi tiết |\n| O | Mở/đóng tùy chọn |\n| D | Đổi giao diện sáng/tối |\n| P | Phát/tạm dừng âm thanh trộn |\n| K | Mở/đóng hướng dẫn phím tắt |\n')
        prediction_inputs = [audio, second, mode, ratio, models, ood_method, normalize, window, calibrated, prob_threshold, reject_threshold, device, state, label_mode]
        prediction_outputs = [result, probabilities, comparison, table, csv, preview, waves, spectrum, scores, state, history_table, detail, analysis_data, history_selection, history_audio, progress]
        prediction = run.click(ui.begin_prediction, outputs=[progress, run], queue=False, show_progress='hidden').then(ui.run_streamed, prediction_inputs, prediction_outputs, concurrency_limit=1, concurrency_id='prediction-jobs', api_name='run_dashboard', trigger_mode='always_last', show_progress='hidden')
        prediction.then(lambda: gr.update(interactive=bool(ready)), outputs=run, queue=False, show_progress='hidden')
        invalidation_outputs = [result, probabilities, comparison, table, csv, waves, spectrum, scores, analysis_data, detail, progress, run, analyses_open, analyses]
        input_invalidations = []
        for event in (audio.upload, audio.clear, audio.stop_recording, second.upload, second.clear, second.stop_recording, mode.change, ratio.release, models.change, normalize.change, window.change, prob_threshold.release, reject_threshold.release, calibrated.change, label_mode.change):
            input_invalidations.append(event(ui.invalidate_prediction, outputs=invalidation_outputs, queue=False, cancels=[prediction], show_progress='hidden'))
        mode.change(lambda value: gr.update(visible=value == 'Trộn âm thanh'), mode, mixing, queue=False)
        ood_warning_toggle.change(lambda enabled: 'ood_warning' if enabled else 'optimal', ood_warning_toggle, ood_method, queue=False)
        ood_warning_toggle.change(ui.invalidate_prediction, outputs=invalidation_outputs, queue=False, cancels=[prediction], show_progress='hidden')
        calibrated.change(lambda value: gr.update(visible=not value), calibrated, custom, queue=False)
        source_check_one = check_one.click(ui.inspect_source, [audio, source_count_one], source_result_one, concurrency_id='prediction-jobs')
        source_check_two = check_two.click(ui.inspect_source, [second, source_count_two], source_result_two, concurrency_id='prediction-jobs')
        for changed in (audio.change, source_count_one.change):
            changed(lambda: 'File 1 hoặc chế độ đã đổi. Bấm kiểm tra lại.', outputs=source_result_one, queue=False, cancels=[source_check_one], show_progress='hidden')
        for changed in (second.change, source_count_two.change):
            changed(lambda: 'File 2 hoặc chế độ đã đổi. Bấm kiểm tra lại.', outputs=source_result_two, queue=False, cancels=[source_check_two], show_progress='hidden')
        mix_preview_button.click(ui.preview_bundle, [audio, second, mode, ratio], [preview, waveform_one, waveform_two, waveform_mixed, filename_mixed], queue=False, api_name='preview_mix')

        def mix_third(first, second_file, extra, target, percentage, originals):
            base = list(originals) if originals else [first, second_file]
            if not extra:
                return (base[0], base[1], None, None, 'Chưa có cụm trộn với âm 3.')
            if not base[0 if target == 'File 1' else 1]:
                return (base[0], base[1], base, None, 'Hãy tải file đích để nghe cụm trộn với âm 3.')
            _, snapshot = ui.preview_with_third(base[0], base[1], extra, target, percentage)
            one, two, _ = ui.apply_third_preview(snapshot, base[0], base[1], extra, target, percentage)
            return (one if target == 'File 1' else base[0], two if target == 'File 2' else base[1], base, snapshot['output'], f"**Cụm {('1+3' if target == 'File 1' else '2+3')}** · {percentage:g}% file đích + {100 - percentage:g}% âm 3. Đã đưa cụm vào {target}.")
        for event in (third.change, third_target.change, third_ratio.release):
            mixed = event(mix_third, [audio, second, third, third_target, third_ratio, third_sources], [audio, second, third_sources, third_preview, third_description], queue=False)
            mixed.then(ui.invalidate_prediction, outputs=invalidation_outputs, queue=False, cancels=[prediction])
            mixed.then(ui.preview_bundle, [audio, second, mode, ratio], [preview, waveform_one, waveform_two, waveform_mixed, filename_mixed], queue=False)
        for component, index in ((audio, 0), (second, 1)):

            def new_source(first, second_file, extra, target, percentage, originals, which=index):
                base = list(originals) if originals else [first, second_file]
                base[which] = first if which == 0 else second_file
                return mix_third(first, second_file, extra, target, percentage, base)
            for event in (component.upload, component.stop_recording, component.clear):
                refreshed = event(new_source, [audio, second, third, third_target, third_ratio, third_sources], [audio, second, third_sources, third_preview, third_description], queue=False)
                refreshed.then(ui.invalidate_prediction, outputs=invalidation_outputs, queue=False, cancels=[prediction])
                refreshed.then(ui.preview_bundle, [audio, second, mode, ratio], [preview, waveform_one, waveform_two, waveform_mixed, filename_mixed], queue=False)
        clear.click(ui.clear_history, outputs=[state, history_table, history_selection, history_audio, history_export], queue=False)
        app.load(ui.restore_history, outputs=[state, history_table, history_selection, history_audio], queue=False)
        app.load(ui.initialize_models, models, outputs=progress, show_progress='hidden', concurrency_id='prediction-jobs')
        history_export_button.click(ui.export_history, state, history_export, queue=False)
        history_selection.change(ui.history_playback, [history_selection, state], history_audio, queue=False, show_progress='hidden')
        history_table.select(ui.select_history_row, state, [history_selection, history_audio], queue=False, show_progress='hidden')
        analysis_button.click(ui.load_analyses, [analyses_open, audio, second, mode, ratio, analysis_data], [analyses_open, analyses, waves, spectrum, scores])
        preview_events = []
        for invalidated in (input_invalidations[i] for i in (0, 2, 3, 5)):
            preview_events.append(invalidated.then(ui.preview_bundle, [audio, second, mode, ratio], [preview, waveform_one, waveform_two, waveform_mixed, filename_mixed], queue=False, trigger_mode='always_last', show_progress='hidden'))
        for event in (mode.change, ratio.release):
            preview_events.append(event(ui.preview_bundle, [audio, second, mode, ratio], [preview, waveform_one, waveform_two, waveform_mixed, filename_mixed], queue=False, trigger_mode='always_last', show_progress='hidden'))
        filename_events = []
        for uploader, source, filename in ((replace_one, audio, filename_one), (replace_two, second, filename_two)):
            replaced = uploader.upload(lambda path: path, uploader, source, queue=False, show_progress='hidden')
            invalidated = replaced.then(ui.invalidate_prediction, outputs=invalidation_outputs, queue=False, cancels=[prediction], show_progress='hidden')
            invalidated.then(ui.source_filename, source, filename, queue=False, show_progress='hidden', preprocess=False)
            invalidated.then(ui.preview_bundle, [audio, second, mode, ratio], [preview, waveform_one, waveform_two, waveform_mixed, filename_mixed], queue=False, trigger_mode='always_last', show_progress='hidden')
        for i in (0, 2, 3, 5):
            invalidated = input_invalidations[i]
            source, filename = (audio, filename_one) if i < 3 else (second, filename_two)
            filename_events.append(invalidated.then(ui.source_filename, source, filename, queue=False, show_progress='hidden', preprocess=False))
        for i, waveform, filename in ((1, waveform_one, filename_one), (4, waveform_two, filename_two)):
            input_invalidations[i].then(lambda: (None, '', '', 'Chưa có âm thanh trộn', 'Chưa chọn tệp'), outputs=[preview, waveform, waveform_mixed, filename_mixed, filename], queue=False, show_progress='hidden')
        reset.click(ui.reset_inputs, outputs=[audio, second, filename_one, filename_two, preview, result, probabilities, comparison, table, csv, waves, spectrum, scores, analysis_data, detail, progress, analyses_open, analyses, waveform_one, waveform_two, waveform_mixed, filename_mixed, run], queue=False, cancels=[prediction], show_progress='hidden')
        reset.click(lambda: ('Tự động', 'Tự động', 'Tự động', 'Chưa kiểm tra File 1.', 'Chưa kiểm tra File 2.'), outputs=[label_mode, source_count_one, source_count_two, source_result_one, source_result_two], queue=False, show_progress='hidden')
        reset.click(lambda: (ood_ready, 'ood_warning' if ood_ready else 'optimal'), outputs=[ood_warning_toggle, ood_method], queue=False, show_progress='hidden')
        reset.click(lambda: (None, 'File 1', 50, None, None, 'Chưa có cụm trộn với âm 3.'), outputs=[third, third_target, third_ratio, third_sources, third_preview, third_description], queue=False, show_progress='hidden')
        theme_button.click(fn=None, js='() => window.urbanToggleTheme()', queue=False)
        realtime_open = gr.State(False)
        realtime_buffer = gr.State(None)
        realtime_toggle.click(lambda opened: (not opened, gr.update(visible=not opened)), realtime_open, [realtime_open, realtime_panel], queue=False)
        realtime_audio.start_recording(lambda: None, outputs=realtime_buffer, queue=False, show_progress='hidden')
        realtime_audio.stop_recording(lambda: None, outputs=realtime_buffer, queue=False, show_progress='hidden')
        realtime_audio.stream(ui.analyze_realtime, [realtime_audio, models, prob_threshold, realtime_buffer], [realtime_status, realtime_result, realtime_buffer], stream_every=2, concurrency_limit=None, concurrency_id='realtime-streams', trigger_mode='always_last', show_progress='hidden', time_limit=3600)
    return app.queue(default_concurrency_limit=1, max_size=8)
