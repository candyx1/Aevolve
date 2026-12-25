from __future__ import annotations

import json
import sqlite3
from pathlib import Path

from .contracts import RawSolve


class AlreadyClaimed(RuntimeError):
    pass


class BudgetExceeded(RuntimeError):
    pass


class Store:
    """SQLite cache and persistent HTTP ledger for one shared API broker."""

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(self.path, timeout=30.0, isolation_level=None)
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.execute("PRAGMA busy_timeout=30000")
        self.db.executescript(
            """
            CREATE TABLE IF NOT EXISTS raw_calls (
                request_key TEXT PRIMARY KEY,
                owner_run TEXT NOT NULL,
                state TEXT NOT NULL,
                raw_json TEXT,
                error_code TEXT,
                updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
            );
            CREATE TABLE IF NOT EXISTS http_attempts (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                run_id TEXT NOT NULL,
                request_key TEXT NOT NULL,
                transport_try INTEGER NOT NULL,
                state TEXT NOT NULL,
                http_status INTEGER,
                usage_json TEXT,
                started_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
            );
            """
        )

    def close(self) -> None:
        self.db.close()

    def load(self, key: str) -> RawSolve | None:
        row = self.db.execute(
            "SELECT state, raw_json FROM raw_calls WHERE request_key=?", (key,)
        ).fetchone()
        if row is not None and row[0] == "DONE":
            return RawSolve.model_validate_json(row[1])
        return None

    def claim(self, key: str, run_id: str) -> None:
        self.db.execute("BEGIN IMMEDIATE")
        try:
            cursor = self.db.execute(
                "INSERT OR IGNORE INTO raw_calls(request_key,owner_run,state) "
                "VALUES(?,?, 'IN_FLIGHT')",
                (key, run_id),
            )
            if cursor.rowcount != 1:
                raise AlreadyClaimed(
                    "request already recorded; inspect IN_FLIGHT/FAILED/UNKNOWN "
                    "instead of silently resampling"
                )
            self.db.execute("COMMIT")
        except BaseException:
            self.db.execute("ROLLBACK")
            raise

    def save_raw(self, key: str, result: RawSolve) -> None:
        cursor = self.db.execute(
            "UPDATE raw_calls SET state='DONE',raw_json=?,error_code=NULL,"
            "updated_at=CURRENT_TIMESTAMP WHERE request_key=? AND state='IN_FLIGHT'",
            (result.model_dump_json(), key),
        )
        if cursor.rowcount != 1:
            raise RuntimeError("invalid cache state while committing raw response")

    def fail(self, key: str, error_code: str, unknown: bool = False) -> None:
        self.db.execute(
            "UPDATE raw_calls SET state=?,error_code=?,updated_at=CURRENT_TIMESTAMP "
            "WHERE request_key=? AND state='IN_FLIGHT'",
            ("UNKNOWN" if unknown else "FAILED", error_code, key),
        )

    def reserve_http(
        self,
        run_id: str,
        key: str,
        transport_try: int,
        max_attempts: int,
    ) -> int:
        self.db.execute("BEGIN IMMEDIATE")
        try:
            count = self.db.execute(
                "SELECT COUNT(*) FROM http_attempts WHERE run_id=?", (run_id,)
            ).fetchone()[0]
            if count >= max_attempts:
                raise BudgetExceeded("persisted per-run HTTP request limit reached")
            cursor = self.db.execute(
                "INSERT INTO http_attempts(run_id,request_key,transport_try,state) "
                "VALUES(?,?,?,'RESERVED')",
                (run_id, key, transport_try),
            )
            attempt_id = int(cursor.lastrowid)
            self.db.execute("COMMIT")
            return attempt_id
        except BaseException:
            self.db.execute("ROLLBACK")
            raise

    def finish_http(
        self,
        attempt_id: int,
        state: str,
        status: int | None,
        usage: dict | None = None,
    ) -> None:
        self.db.execute(
            "UPDATE http_attempts SET state=?,http_status=?,usage_json=? WHERE id=?",
            (
                state,
                status,
                json.dumps(usage, ensure_ascii=False) if usage is not None else None,
                attempt_id,
            ),
        )

    def snapshot(self, run_id: str) -> dict[str, int]:
        rows = self.db.execute(
            "SELECT state,COUNT(*) FROM http_attempts WHERE run_id=? GROUP BY state",
            (run_id,),
        ).fetchall()
        return {str(state): int(count) for state, count in rows}

