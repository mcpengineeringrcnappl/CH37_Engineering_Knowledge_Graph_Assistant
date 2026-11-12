"""Workspace-bound SQLite memory and derived-context invalidation exercise."""

import json
import sqlite3
import tempfile
from pathlib import Path


class MemoryStore:
    def __init__(self, path, workspace):
        self.database = sqlite3.connect(path)
        self.workspace = workspace
        self.database.executescript("""
            CREATE TABLE IF NOT EXISTS memory (
                workspace TEXT, identifier TEXT, version INTEGER NOT NULL,
                content TEXT, PRIMARY KEY (workspace, identifier));
            CREATE TABLE IF NOT EXISTS context (
                workspace TEXT, identifier TEXT, version INTEGER NOT NULL,
                content TEXT NOT NULL, PRIMARY KEY (workspace, identifier));
            CREATE TABLE IF NOT EXISTS audit (
                workspace TEXT, identifier TEXT, version INTEGER, action TEXT);
        """)

    def close(self):
        self.database.close()

    def change(self, identifier, content, expected_version):
        if content is not None and not 1 <= len(content) <= 1000:
            raise ValueError("Memory content must contain 1 to 1000 characters")
        with self.database:
            self.database.execute("BEGIN IMMEDIATE")
            row = self.database.execute("SELECT version FROM memory WHERE workspace=? AND identifier=?",
                                        (self.workspace, identifier)).fetchone()
            actual = row[0] if row else 0
            if actual != expected_version:
                raise ValueError("Stale memory version")
            version = actual + 1
            self.database.execute("INSERT INTO memory VALUES (?, ?, ?, ?) ON CONFLICT(workspace, identifier) DO UPDATE SET version=excluded.version, content=excluded.content",
                                  (self.workspace, identifier, version, content))
            self.database.execute("DELETE FROM context WHERE workspace=? AND identifier=?", (self.workspace, identifier))
            self.database.execute("INSERT INTO audit VALUES (?, ?, ?, ?)",
                                  (self.workspace, identifier, version, "delete" if content is None else "correct"))
        return version

    def recall(self, identifier):
        with self.database:
            self.database.execute("BEGIN IMMEDIATE")
            row = self.database.execute("SELECT version, content FROM memory WHERE workspace=? AND identifier=? AND content IS NOT NULL",
                                        (self.workspace, identifier)).fetchone()
            if row is None:
                return None
            self.database.execute("INSERT OR REPLACE INTO context VALUES (?, ?, ?, ?)",
                                  (self.workspace, identifier, *row))
        return {"version": row[0], "content": row[1]}

    def cached(self, identifier):
        row = self.database.execute("SELECT content FROM context WHERE workspace=? AND identifier=?",
                                    (self.workspace, identifier)).fetchone()
        return row[0] if row else None


def exercise():
    with tempfile.TemporaryDirectory() as directory:
        store = MemoryStore(Path(directory) / "memory.sqlite", "training")
        try:
            store.change("budget", "Budget is EUR 100 per day.", 0)
            before = store.recall("budget")
            store.change("budget", "Budget is EUR 120 per day.", 1)
            correction_invalidated = store.cached("budget") is None
            corrected = store.recall("budget")
            store.change("budget", None, 2)
            return {"before": before, "corrected": corrected,
                    "correction_invalidated_context": correction_invalidated,
                    "deleted_from_recall": store.recall("budget") is None,
                    "deleted_from_context": store.cached("budget") is None,
                    "scope": "Logical deletion in this SQLite store and its context table; not backups or model unlearning."}
        finally:
            store.close()


if __name__ == "__main__":
    print(json.dumps(exercise(), indent=2))