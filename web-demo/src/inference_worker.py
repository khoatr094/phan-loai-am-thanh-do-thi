"""Disposable inference process: a stuck native call cannot block the web server."""
import atexit
import multiprocessing as mp
import threading
import time

def _serve(connection):
    import os
    import torch
    torch.set_num_threads(max(1, int(os.environ.get('OMP_NUM_THREADS', '2'))))
    from . import ood_dashboard_ui as ui
    while True:
        try:
            operation, arguments = connection.recv()
        except EOFError:
            return
        try:
            if operation == 'initialize':
                device = ui.engine.automatic_device()
                for name in arguments:
                    ui.engine.warm_model(name, device)
                result = device
            elif operation == 'realtime':
                result = ui.classify_realtime(*arguments)
            elif operation == 'source_preview':
                result = ui.inspect_source_local(*arguments)
            else:
                arguments = list(arguments)
                if len(arguments) > 11 and arguments[11] == 'auto':
                    arguments[11] = ui.engine.automatic_device()
                result = ui.run_dashboard(*arguments, on_prediction=lambda *items: connection.send(('prediction', items)))
            connection.send(('done', result))
        except Exception as exc:
            connection.send(('error', f'{type(exc).__name__}: {exc}'))

class InferenceWorker:

    def __init__(self):
        self.lock = threading.Lock()
        self.process = None
        self.connection = None
        self.initialized_models = set()
        self.initialized_device = None

    def close(self):
        self.initialized_models.clear()
        self.initialized_device = None
        if self.process is not None:
            if self.process.is_alive():
                self.process.terminate()
            self.process.join(timeout=2)
            if self.process.is_alive():
                self.process.kill()
                self.process.join(timeout=2)
            self.process.close()
            self.process = None
        if self.connection is not None:
            self.connection.close()
            self.connection = None

    def execute(self, operation, arguments, timeout=180, cancelled=lambda: False):
        if not self.lock.acquire(blocking=False):
            raise RuntimeError('Đang có tác vụ khác. Hãy chờ hoặc bấm Đặt lại rồi thử lại.')
        completed = False
        try:
            if operation == 'initialize' and self.process is not None and self.process.is_alive() and (self.initialized_device is not None) and (set(arguments) <= self.initialized_models):
                completed = True
                yield ('done', self.initialized_device)
                return
            if self.process is None or not self.process.is_alive():
                self.close()
                context = mp.get_context('spawn')
                self.connection, child = context.Pipe()
                self.process = context.Process(target=_serve, args=(child,), daemon=True)
                self.process.start()
                child.close()
            self.connection.send((operation, arguments))
            deadline = time.monotonic() + timeout
            while True:
                if cancelled():
                    raise InterruptedError('Đã dừng xử lý.')
                if time.monotonic() >= deadline:
                    raise TimeoutError('Quá thời gian chờ. Đã dừng tiến trình xử lý; hãy thử tệp ngắn hơn hoặc ít mô hình hơn.')
                if self.connection.poll(0.1):
                    kind, payload = self.connection.recv()
                    if kind == 'error':
                        raise RuntimeError(payload)
                    if kind == 'done':
                        if operation == 'initialize':
                            self.initialized_models.update(arguments)
                            self.initialized_device = payload
                        completed = True
                    yield (kind, payload)
                    if completed:
                        return
                elif not self.process.is_alive():
                    raise RuntimeError('Tiến trình mô hình đã dừng. Bạn có thể thử lại.')
        finally:
            if not completed:
                self.close()
            self.lock.release()
WORKER = InferenceWorker()
atexit.register(WORKER.close)
