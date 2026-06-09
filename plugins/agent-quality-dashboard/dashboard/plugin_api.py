"""Agent Quality Dashboard — FastAPI backend.

Mounted at /api/plugins/agent-quality/ by the web dashboard plugin system.
Provides quality scores and memory audit data from the local SessionDB.
"""

from __future__ import annotations

import os
from datetime import datetime, timedelta, timezone as tz
from typing import Any, Dict, List, Optional

from fastapi import APIRouter, HTTPException, Query
from pydantic import BaseModel

router = APIRouter()

# -----------------------------------------------------------------------------


class M1M5Schema(BaseModel):
    m1: float = 0.0
    m2: float = 0.0
    m3: float = 0.0
    m4: float = 0.0
    m5: float = 0.0
    total: float = 0.0
    bucket: str = "unknown"


class SessionQualitySchema(BaseModel):
    session_id: str
    agent_id: str = "hermes-default"
    user_id: str = ""
    title: str = ""
    total_turns: int = 0
    total_tools: int = 0
    total_delegations: int = 0
    m1_m5: M1M5Schema
    memory_stats: Dict[str, Any] = {}
    platform: str = ""
    model: str = ""
    started_at: Optional[str] = None
    last_active: Optional[str] = None


class SessionListItem(BaseModel):
    session_id: str
    title: str = ""
    total_score: float = 0.0
    bucket: str = "unknown"
    total_turns: int = 0
    started_at: Optional[str] = None
    last_active: Optional[str] = None


# -----------------------------------------------------------------------------


def _get_session_db():
    """Lazily resolve the SessionDB path and return a SessionDB instance."""
    from hermes_state import SessionDB

    db_path = os.environ.get("HERMES_STATE_DB", "")
    if not db_path:
        default_paths = [
            os.path.expanduser("~/.hermes/state.db"),
            os.path.expanduser("~/.hermes/state/hermes_state.db"),
        ]
        for p in default_paths:
            if os.path.exists(p):
                db_path = p
                break

    if not db_path or not os.path.exists(db_path):
        raise HTTPException(503, "hermes_state.db not found. Set HERMES_STATE_DB env var.")

    return SessionDB(db_path)


def _compute_m1_m5(db, session_id: str) -> M1M5Schema:
    """Compute M1-M5 scores for a session using InsightsEngine."""
    try:
        from agent.insights import InsightsEngine
        from agent.acc_sync import M1M5Scores

        insights = InsightsEngine(session_db=db, session_id=session_id)
        scores = insights.compute_m1_m5_scores(session_id=session_id)
        if isinstance(scores, M1M5Scores):
            scores._ensure_computed()
            return M1M5Schema(
                m1=scores.m1, m2=scores.m2, m3=scores.m3,
                m4=scores.m4, m5=scores.m5,
                total=scores.total, bucket=scores.bucket,
            )
        # scores may already be a dict
        return M1M5Schema(**(scores if isinstance(scores, dict) else {}))
    except Exception:
        return M1M5Schema()


def _count_turns_tools(messages: List[Dict]) -> tuple[int, int]:
    turns = sum(1 for m in messages if m.get("type") == "user")
    tools = sum(
        1 for m in messages
        if m.get("type") == "assistant" and m.get("tool_calls")
    )
    return turns, tools


# -----------------------------------------------------------------------------


@router.get("/sessions", response_model=List[SessionListItem])
def list_sessions(
    limit: int = Query(20, ge=1, le=200),
    days: int = Query(7, ge=1, le=365),
):
    """List recent sessions with their quality scores (summary only)."""
    db = _get_session_db()
    cutoff = datetime.now(tz.utc) - timedelta(days=days)
    sessions = db.get_recent_sessions(limit=limit, cutoff=cutoff.isoformat())

    result: List[SessionListItem] = []
    for s in sessions:
        sid = s["id"]
        messages = db.get_messages(sid) or []
        turns, tools = _count_turns_tools(messages)
        m1_m5 = _compute_m1_m5(db, sid)

        result.append(SessionListItem(
            session_id=sid,
            title=s.get("title", "") or "",
            total_score=m1_m5.total,
            bucket=m1_m5.bucket,
            total_turns=turns,
            started_at=str(s.get("started_at", "")) or None,
            last_active=str(s.get("last_active", "")) or None,
        ))

    return result


@router.get("/sessions/{session_id}", response_model=SessionQualitySchema)
def get_session_quality(session_id: str):
    """Full quality breakdown for one session."""
    db = _get_session_db()
    session_row = db.get_session(session_id)
    if not session_row:
        raise HTTPException(404, f"Session not found: {session_id}")

    messages = db.get_messages(session_id) or []
    turns, tools = _count_turns_tools(messages)
    m1_m5 = _compute_m1_m5(db, session_id)

    try:
        mem_stats = db.get_memory_operation_stats(session_id=session_id) or {}
    except Exception:
        mem_stats = {}

    delegations = sum(
        1 for m in messages
        if m.get("type") == "assistant"
        and "delegating" in str(m.get("content", "")).lower()
    )

    return SessionQualitySchema(
        session_id=session_id,
        agent_id=os.environ.get("ACC_AGENT_ID", "hermes-default"),
        user_id=session_row.get("user_id", "") or "",
        title=session_row.get("title", "") or "",
        total_turns=turns,
        total_tools=tools,
        total_delegations=delegations,
        m1_m5=m1_m5,
        memory_stats=mem_stats,
        platform=session_row.get("platform", "") or "",
        model=session_row.get("model", "") or "",
        started_at=str(session_row.get("started_at", "")) or None,
        last_active=str(messages[-1].get("timestamp", "") if messages else "") or None,
    )


@router.get("/memory-ops", response_model=List[Dict[str, Any]])
def get_memory_ops(
    session_id: Optional[str] = None,
    provider: Optional[str] = None,
    operation: Optional[str] = None,
    limit: int = Query(50, ge=1, le=500),
    offset: int = Query(0, ge=0),
):
    """Raw memory operation audit log entries."""
    db = _get_session_db()
    try:
        logs = db.get_memory_operation_logs(
            session_id=session_id or None,
            provider=provider or None,
            operation=operation or None,
            limit=limit,
            offset=offset,
        )
        return logs
    except Exception as e:
        raise HTTPException(500, str(e))


@router.get("/memory-stats", response_model=Dict[str, Any])
def get_memory_stats(
    session_id: Optional[str] = None,
    provider: Optional[str] = None,
):
    """Aggregated memory operation stats (for memory efficiency dashboard)."""
    db = _get_session_db()
    try:
        return db.get_memory_operation_stats(
            session_id=session_id or None,
            provider=provider or None,
        ) or {}
    except Exception:
        return {}