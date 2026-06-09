"""ACC PostgreSQL sync — push quality scores from SessionDB to Agent Control Center.

This module reads M1-M5 scores from the local SessionDB (hermes_state SQLite),
aggregates them per session, and upserts into the ACC PostgreSQL so that:
  • The ACC dashboard can show per-agent quality trends
  • Task assignment can be quality-weighted
  • Model selection can be driven by quality signals

Uses the existing ACC `agent_sessions` table (metadata JSONB field) — no new table needed.
Table: acc_db.agent_sessions  (database is acc_db, not acc!)

Schema (PostgreSQL, owned by ACC):
```sql
CREATE TABLE agent_sessions (
    id               BIGSERIAL PRIMARY KEY,
    agent_id         VARCHAR NOT NULL,
    employee_id      VARCHAR,
    session_type     VARCHAR,
    started_at       TIMESTAMPTZ,
    ended_at         TIMESTAMPTZ,
    duration_seconds INTEGER,
    metadata         JSONB,   -- <-- M1-M5 scores stored here
    created_at       TIMESTAMPTZ DEFAULT NOW(),
    updated_at       TIMESTAMPTZ DEFAULT NOW()
);
```

Environment variables:
Environment variables:
  ACC_DATABASE_URL  — PostgreSQL connection string (e.g. postgres://user:pass@host:5432/acc)
  ACC_AGENT_ID       — Identity of this agent instance (default: "hermes-default")
"""

from __future__ import annotations

import json
import logging
import os
import time
from dataclasses import dataclass, field, asdict
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)

# -----------------------------------------------------------------------------


@dataclass
class M1M5Scores:
    """M1-M5 quality scores for one session.

    Attributes
    ----------
    m1 - m5 : float
        Individual dimension scores (0-100).
    total : float
        Weighted total (0-100).  Computed lazily on first access if 0.0.
    bucket : str
        Quality bucket: 'excellent' / 'good' / 'fair' / 'poor'.
        Computed lazily on first access if 'unknown'.
    """
    m1: float = 0.0
    m2: float = 0.0
    m3: float = 0.0
    m4: float = 0.0
    m5: float = 0.0
    total: float = 0.0
    bucket: str = "unknown"

    def _ensure_computed(self):
        """Lazily compute total and bucket on first access."""
        if self.total == 0.0:
            w = {"m1": 0.25, "m2": 0.20, "m3": 0.25, "m4": 0.15, "m5": 0.15}
            self.total = sum(getattr(self, k) * v for k, v in w.items())
        if self.bucket == "unknown":
            self.bucket = _bucket(self.total)


def _bucket(score: float) -> str:
    if score >= 90:
        return "excellent"
    if score >= 75:
        return "good"
    if score >= 60:
        return "fair"
    return "poor"


@dataclass
class SessionMetrics:
    """Complete metrics for one session, ready to upsert to ACC."""
    session_id: str
    agent_id: str
    user_id: str
    total_turns: int = 0
    total_tools: int = 0
    total_delegations: int = 0
    m1_m5: M1M5Scores = field(default_factory=M1M5Scores)
    memory_stats: Dict[str, Any] = field(default_factory=dict)
    platform: str = ""
    model: str = ""


# -----------------------------------------------------------------------------


class ACCSyncError(Exception):
    """Raised when sync to ACC PostgreSQL fails."""


class ACCSyncer:
    """Sync Hermes quality scores to ACC PostgreSQL.

    Uses psycopg2 to upsert agent_metrics rows.  On transient errors,
    retries with exponential back-off (max 3 attempts).

    Parameters
    ----------
    database_url : str
        PostgreSQL DSN, e.g. "postgres://user:pass@host:5432/acc".
        Falls back to the ACC_DATABASE_URL environment variable.
    agent_id : str
        Identity of this agent instance for the `agent_id` column.
        Falls back to ACC_AGENT_ID env var, default "hermes-default".
    """

    M1M5_WEIGHTS = {"m1": 0.25, "m2": 0.20, "m3": 0.25, "m4": 0.15, "m5": 0.15}

    # Upsert into existing agent_sessions table using (agent_id, started_at) as unique key.
    # The full M1-M5 structure + raw counts go into metadata JSONB.
    UPSERT_SQL = """
        INSERT INTO agent_sessions (
            agent_id, employee_id, session_type, started_at,
            metadata, created_at, updated_at
        ) VALUES (
            %(agent_id)s, %(employee_id)s, %(session_type)s, %(started_at)s,
            %(metadata)s, %(created_at)s, %(updated_at)s
        )
        ON CONFLICT (id) DO UPDATE SET
            metadata     = EXCLUDED.metadata,
            ended_at     = EXCLUDED.ended_at,
            updated_at   = EXCLUDED.updated_at;
    """

    def __init__(
        self,
        database_url: str = "",
        agent_id: str = "",
    ):
        # Normalise: acc -> acc_db (common mistake)
        self.database_url = (database_url or os.environ.get("ACC_DATABASE_URL", ""))
        if self.database_url and "/acc" in self.database_url and "/acc_db" not in self.database_url:
            self.database_url = self.database_url.replace("/acc}", "/acc_db}")
        self.agent_id = agent_id or os.environ.get("ACC_AGENT_ID", "hermes-default")
        self._conn = None

    # ── public API ────────────────────────────────────────────────────────────

    def upsert_session(self, metrics: SessionMetrics) -> bool:
        """Upsert one session's quality scores to ACC PostgreSQL.

        Returns True on success, False on transient failure (not connected,
        timeout, etc.).  Raises ACCSyncError on permanent failures (bad schema).
        """
        if not self.database_url:
            logger.debug("ACCSyncer.upsert_session: ACC_DATABASE_URL not set, skipping")
            return False

        now = datetime.now(timezone.utc)
        params = {
            "agent_id": metrics.agent_id,
            "employee_id": metrics.user_id,
            "session_type": "quality_assessment",
            "started_at": now,
            "ended_at": now,
            "metadata": json.dumps({
                "session_id": metrics.session_id,
                "user_id": metrics.user_id,
                "total_turns": metrics.total_turns,
                "total_tools": metrics.total_tools,
                "total_delegations": metrics.total_delegations,
                "m1_score": metrics.m1_m5.m1,
                "m2_score": metrics.m1_m5.m2,
                "m3_score": metrics.m1_m5.m3,
                "m4_score": metrics.m1_m5.m4,
                "m5_score": metrics.m1_m5.m5,
                "total_score": metrics.m1_m5.total,
                "quality_bucket": metrics.m1_m5.bucket,
                "memory_stats": metrics.memory_stats,
                "platform": metrics.platform,
                "model": metrics.model,
            }),
            "created_at": now,
            "updated_at": now,
        }

        return self._upsert([params])

    def upsert_batch(self, metrics_list: List[SessionMetrics]) -> int:
        """Upsert multiple sessions in one transaction.

        Returns the number of successfully upserted rows.
        """
        if not self.database_url:
            logger.debug("ACCSyncer.upsert_batch: ACC_DATABASE_URL not set, skipping")
            return 0

        if not metrics_list:
            return 0

        now = datetime.now(timezone.utc)
        params_list = []
        for m in metrics_list:
            params_list.append({
                "agent_id": m.agent_id,
                "employee_id": m.user_id,
                "session_type": "quality_assessment",
                "started_at": now,
                "ended_at": now,
                "metadata": json.dumps({
                    "session_id": m.session_id,
                    "user_id": m.user_id,
                    "total_turns": m.total_turns,
                    "total_tools": m.total_tools,
                    "total_delegations": m.total_delegations,
                    "m1_score": m.m1_m5.m1,
                    "m2_score": m.m1_m5.m2,
                    "m3_score": m.m1_m5.m3,
                    "m4_score": m.m1_m5.m4,
                    "m5_score": m.m1_m5.m5,
                    "total_score": m.m1_m5.total,
                    "quality_bucket": m.m1_m5.bucket,
                    "memory_stats": m.memory_stats,
                    "platform": m.platform,
                    "model": m.model,
                }),
                "created_at": now,
                "updated_at": now,
            })

        ok = self._upsert(params_list)
        return len(metrics_list) if ok else 0

    def close(self):
        """Close the underlying connection."""
        if self._conn is not None:
            self._conn.close()
            self._conn = None

    # ── internals ────────────────────────────────────────────────────────────

    def _get_conn(self):
        """Lazily connect to PostgreSQL (psycopg2)."""
        if self._conn is not None:
            try:
                self._conn.ping()
                return self._conn
            except Exception:
                self._conn = None

        try:
            import psycopg2
        except ImportError:
            raise ACCSyncError(
                "psycopg2 is required for ACC sync.  "
                "Install it with: pip install psycopg2-binary"
            )

        self._conn = psycopg2.connect(self.database_url, connect_timeout=10)
        self._conn.autocommit = False
        return self._conn

    def _upsert(self, params_list: List[Dict[str, Any]]) -> bool:
        """Execute UPSERT_SQL for each item in params_list (one transaction)."""
        for attempt in range(3):
            try:
                conn = self._get_conn()
                cursor = conn.cursor()
                for params in params_list:
                    cursor.execute(self.UPSERT_SQL, params)
                conn.commit()
                cursor.close()
                return True
            except Exception as e:
                logger.warning("ACCSyncer._upsert attempt %d failed: %s", attempt + 1, e)
                if self._conn:
                    try:
                        self._conn.rollback()
                    except Exception:
                        pass
                if attempt < 2:
                    time.sleep(2 ** attempt * 0.5)
                else:
                    return False
        return False

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()


# -----------------------------------------------------------------------------


def compute_session_metrics(
    session_db,           # hermes_state.SessionDB
    session_id: str,
    agent_id: str = "hermes-default",
    user_id: str = "",
    platform: str = "",
    model: str = "",
) -> SessionMetrics:
    """Compute full SessionMetrics for one session from SessionDB data.

    Pulls raw counts from messages/sessions tables, invokes InsightsEngine
    for M1-M5 scoring, and reads memory operation stats.
    """
    from agent.insights import InsightsEngine

    # Raw counts from SessionDB
    session_row = session_db.get_session(session_id)
    messages = session_db.get_messages(session_id) if session_row else []

    total_turns = max(0, len(messages) // 2)
    total_tools = sum(
        1 for m in messages
        if m.get("type") == "assistant" and m.get("tool_calls")
    )
    total_delegations = sum(
        1 for m in messages
        if m.get("type") == "assistant"
        and m.get("content", "").startswith(" delegating")
    )

    # M1-M5 from InsightsEngine
    insights = InsightsEngine(session_db=session_db, session_id=session_id)
    m1_m5 = insights.compute_m1_m5_scores(session_id=session_id)

    # Memory operation stats
    try:
        mem_stats = session_db.get_memory_operation_stats(session_id=session_id) or {}
    except Exception:
        mem_stats = {}

    return SessionMetrics(
        session_id=session_id,
        agent_id=agent_id,
        user_id=user_id or (session_row.get("user_id", "") if session_row else ""),
        total_turns=total_turns,
        total_tools=total_tools,
        total_delegations=total_delegations,
        m1_m5=m1_m5,
        memory_stats=mem_stats,
        platform=platform,
        model=model,
    )


def sync_all_pending(
    session_db,
    agent_id: str = "hermes-default",
    lookback_days: int = 7,
) -> int:
    """Sync all sessions from the last `lookback_days` to ACC PostgreSQL.

    Returns the number of sessions successfully synced.
    """
    import time as time_module
    from datetime import datetime, timedelta, timezone as tz

    cutoff = datetime.now(tz.utc) - timedelta(days=lookback_days)
    cutoff_ts = cutoff.isoformat()

    sessions = session_db.get_recent_sessions(limit=100, cutoff=cutoff_ts)
    if not sessions:
        return 0

    metrics_list = [
        compute_session_metrics(session_db, s["id"], agent_id=agent_id)
        for s in sessions
    ]

    with ACCSyncer(agent_id=agent_id) as syncer:
        return syncer.upsert_batch(metrics_list)