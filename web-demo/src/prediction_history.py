"""Durable prediction metadata, independent of the web session and source code."""
import json
import sqlite3
from contextlib import contextmanager
from pathlib import Path


class HistoryStore:
    def __init__(self, path):
        self.path = Path(path)

    @contextmanager
    def connect(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        connection = sqlite3.connect(self.path, timeout=15)
        connection.execute('PRAGMA journal_mode=WAL')
        connection.execute('PRAGMA synchronous=FULL')
        connection.execute('CREATE TABLE IF NOT EXISTS predictions '
                           '(id TEXT PRIMARY KEY, created_at TEXT NOT NULL, payload TEXT NOT NULL)')
        try:
            with connection:
                yield connection
        finally:
            connection.close()

    def add(self, entry):
        with self.connect() as connection:
            connection.execute('INSERT INTO predictions VALUES (?,?,?) '
                               'ON CONFLICT(id) DO UPDATE SET payload=excluded.payload',
                               (entry['id'], entry.get('created_at',entry['time']),
                                json.dumps(entry, ensure_ascii=False)))

    def load(self):
        with self.connect() as connection:
            return [json.loads(row[0]) for row in connection.execute(
                'SELECT payload FROM predictions ORDER BY created_at DESC, rowid DESC')]

    def clear(self):
        with self.connect() as connection:
            connection.execute('DELETE FROM predictions')
