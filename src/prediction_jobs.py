"""Cooperative pause/cancel between model windows, isolated per browser session."""
import threading
import time


class JobCancelled(Exception):
    pass


class PredictionJob:
    def __init__(self):
        self.condition=threading.Condition()
        self.paused=False
        self.cancelled=False
        self.paused_at=None
        self.total_paused=0.

    def checkpoint(self):
        with self.condition:
            while self.paused and not self.cancelled:
                self.condition.wait()
            if self.cancelled:
                raise JobCancelled()

    def toggle_pause(self):
        with self.condition:
            if self.cancelled:
                return False
            self.paused=not self.paused
            if self.paused:
                self.paused_at=time.perf_counter()
            else:
                self.total_paused+=time.perf_counter()-self.paused_at
                self.paused_at=None
                self.condition.notify_all()
            return self.paused

    def cancel(self):
        with self.condition:
            self.cancelled=True
            self.condition.notify_all()

    def clock(self):
        with self.condition:
            now=time.perf_counter()
            pending=now-self.paused_at if self.paused_at is not None else 0.
            return now-self.total_paused-pending


class JobRegistry:
    def __init__(self):
        self.lock=threading.Lock()
        self.jobs={}

    def start(self,session):
        with self.lock:
            old=self.jobs.get(session)
            if old:old.cancel()
            job=PredictionJob()
            self.jobs[session]=job
            return job

    def get(self,session):
        with self.lock:
            return self.jobs.get(session)

    def cancel(self,session):
        with self.lock:
            job=self.jobs.pop(session,None)
            if job:job.cancel()

    def current(self,session,job):
        with self.lock:
            return self.jobs.get(session) is job

    def finish(self,session,job):
        with self.lock:
            if self.jobs.get(session) is job:
                self.jobs.pop(session,None)
