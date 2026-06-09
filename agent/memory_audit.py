"""MemoryAuditLogger — granular operation audit for the Memory system.

Records every memory operation (prefetch, sync, tool_call, lifecycle hooks)
into the SessionDB WAL database via log_memory_operation().
This gives us the data needed to compute M2 (Memory Efficiency) scores
and enables retrospective analysis of how the agent uses its memory.

Usage in run_agent.py / agent_init.py:
    from agent.memory_audit import MemoryAuditLogger
    audit_logger = MemoryAuditLogger(db_path=str(session_db.db_path))
    memory_manager = MemoryManager(audit_logger=audit_logger)

Lifecycle hook coverage:
    - prefetch_all()     → 'prefetch' operation
    - sync_all()         → 'sync' operation
    - handle_tool_call() → 'tool_call' operation
    - on_turn_start()    → 'on_turn_start' hook
    - on_memory_write()   → 'on_memory_write' hook
    - on_session_switch()→ 'on_session_switch' hook
    - on_delegation()    → 'on_delegation' hook
"""

from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, TYPE_CHECKING

if TYPE_CHECKING:
    from hermes_state import SessionDB

logger = logging.getLogger(__name__)

# -----------------------------------------------------------------------------


class MemoryAuditLogger:
    """Thread-safe memory operation audit logger.

    Thin wrapper around SessionDB.log_memory_operation().
    Can operate in two modes:
      1. "sessiondb" mode — accepts an existing SessionDB instance
      2. "standalone" mode — accepts a db_path and opens its own connection

    All logging methods are non-blocking: failures are logged and swallowed
    so they never disrupt the agent's primary operation.
    """

    def __init__(
        self,
        db_path: Optional[str] = None,
        session_db: Optional["SessionDB"] = None,
    ) -> None:
        """Initialize the audit logger.

        Args:
            db_path: Path to the SQLite WAL database (standalone mode).
            session_db: Existing SessionDB instance (sessiondb mode).
                     One of db_path or session_db must be provided.
        """
        if session_db is not None:
            self._db: Optional["SessionDB"] = session_db
            self._db_path: Optional[str] = None
        elif db_path is not None:
            self._db_path = str(db_path)
            self._db = None
        else:
            raise ValueError("Either db_path or session_db must be provided")

    # -- Public API ------------------------------------------------------------

    def log(
        self,
        session_id: str,
        provider: str,
        operation: str,
        tool_name: str = None,
        query_text: str = None,
        result_count: int = 0,
        latency_ms: int = 0,
        hit_memory_level: str = None,
        memory_context_chars: int = 0,
        success: bool = True,
        error: str = None,
        metadata: Dict[str, Any] = None,
    ) -> None:
        """Log a single memory operation.

        All parameters map directly to columns in memory_audit_log.
        Failures are swallowed silently.
        """
        try:
            self._get_db().log_memory_operation(
                session_id=session_id,
                provider=provider,
                operation=operation,
                tool_name=tool_name,
                query_text=query_text,
                result_count=result_count,
                latency_ms=latency_ms,
                hit_memory_level=hit_memory_level,
                memory_context_chars=memory_context_chars,
                success=success,
                error=error,
                metadata=metadata,
            )
        except Exception as e:
            logger.debug("MemoryAuditLogger.log() failed (non-fatal): %s", e)

    def log_prefetch(
        self,
        session_id: str,
        provider: str,
        query_text: str,
        result_count: int,
        latency_ms: int,
        hit_memory_level: str = None,
        memory_context_chars: int = 0,
        success: bool = True,
        error: str = None,
    ) -> None:
        """Log a prefetch_all() call."""
        self.log(
            session_id=session_id,
            provider=provider,
            operation="prefetch",
            query_text=query_text,
            result_count=result_count,
            latency_ms=latency_ms,
            hit_memory_level=hit_memory_level,
            memory_context_chars=memory_context_chars,
            success=success,
            error=error,
        )

    def log_sync(
        self,
        session_id: str,
        provider: str,
        memory_context_chars: int = 0,
        latency_ms: int = 0,
        success: bool = True,
        error: str = None,
    ) -> None:
        """Log a sync_all() call."""
        self.log(
            session_id=session_id,
            provider=provider,
            operation="sync",
            memory_context_chars=memory_context_chars,
            latency_ms=latency_ms,
            success=success,
            error=error,
        )

    def log_tool_call(
        self,
        session_id: str,
        provider: str,
        tool_name: str,
        latency_ms: int = 0,
        success: bool = True,
        error: str = None,
    ) -> None:
        """Log a handle_tool_call() invocation."""
        self.log(
            session_id=session_id,
            provider=provider,
            operation="tool_call",
            tool_name=tool_name,
            latency_ms=latency_ms,
            success=success,
            error=error,
        )

    def log_hook(
        self,
        session_id: str,
        provider: str,
        hook_name: str,
        latency_ms: int = 0,
        hit_memory_level: str = None,
        success: bool = True,
        error: str = None,
        metadata: Dict[str, Any] = None,
    ) -> None:
        """Log a lifecycle hook invocation (on_turn_start, on_memory_write, etc.)."""
        self.log(
            session_id=session_id,
            provider=provider,
            operation=hook_name,
            latency_ms=latency_ms,
            hit_memory_level=hit_memory_level,
            success=success,
            error=error,
            metadata=metadata,
        )

    def get_stats(
        self,
        session_id: str = None,
        provider: str = None,
        since: float = None,
    ) -> Dict[str, Any]:
        """Get aggregated operation statistics."""
        try:
            return self._get_db().get_memory_operation_stats(
                session_id=session_id,
                provider=provider,
                since=since,
            )
        except Exception as e:
            logger.debug("MemoryAuditLogger.get_stats() failed: %s", e)
            return {}

    def get_logs(
        self,
        session_id: str = None,
        provider: str = None,
        operation: str = None,
        cutoff: float = None,
        limit: int = 100,
    ) -> List[Dict[str, Any]]:
        """Fetch operation logs with optional filters."""
        try:
            return self._get_db().get_memory_operation_logs(
                session_id=session_id,
                provider=provider,
                operation=operation,
                cutoff=cutoff,
                limit=limit,
            )
        except Exception as e:
            logger.debug("MemoryAuditLogger.get_logs() failed: %s", e)
            return []

    # -- Internal --------------------------------------------------------------

    def _get_db(self) -> "SessionDB":
        """Lazily connect to SessionDB (standalone mode only)."""
        if self._db is not None:
            return self._db
        # Import here to avoid circular imports at module load time
        from hermes_state import SessionDB

        self._db = SessionDB(db_path=self._db_path)
        return self._db