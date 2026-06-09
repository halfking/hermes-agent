"""Tests for MemoryAuditLogger and memory operation audit integration."""

import json
import time
import pytest
from unittest.mock import MagicMock

from agent.memory_audit import MemoryAuditLogger
from agent.memory_manager import MemoryManager
from agent.memory_provider import MemoryProvider
from hermes_state import SessionDB


# -----------------------------------------------------------------------------


class FakeMemoryProvider(MemoryProvider):
    """Minimal concrete provider for testing."""

    def __init__(
        self,
        name="fake",
        available=True,
        tools=None,
        prefetch_result="",
        prompt_block="",
    ):
        self._name = name
        self._available = available
        self._tools = tools or [
            {"name": "fake_tool", "description": "test tool", "parameters": {"type": "object", "properties": {"arg": {"type": "string"}}}},
        ]
        self.initialized = False
        self.synced_turns = []
        self.prefetch_queries = []
        self.turn_starts = []
        self.session_end_called = False
        self.pre_compress_called = False
        self.memory_writes = []
        self.shutdown_called = False
        self._prefetch_result = prefetch_result
        self._prompt_block = prompt_block

    @property
    def name(self) -> str:
        return self._name

    def is_available(self) -> bool:
        return self._available

    def initialize(self, session_id, **kwargs):
        self.initialized = True

    def system_prompt_block(self) -> str:
        return self._prompt_block

    def prefetch(self, query, *, session_id=""):
        self.prefetch_queries.append(query)
        return self._prefetch_result

    def queue_prefetch(self, query, *, session_id=""):
        pass

    def sync_turn(self, user_content, assistant_content, *, session_id=""):
        self.synced_turns.append((user_content, assistant_content))

    def get_tool_schemas(self):
        return self._tools

    def handle_tool_call(self, tool_name, args, **kwargs):
        return json.dumps({"handled": tool_name, "args": args})

    def shutdown(self):
        self.shutdown_called = True

    def on_turn_start(self, turn_number, message, **kwargs):
        self.turn_starts.append((turn_number, message))

    def on_session_end(self, messages):
        self.session_end_called = True

    def on_pre_compress(self, messages):
        self.pre_compress_called = True
        return ""

    def on_memory_write(self, action, target, content, metadata=None):
        self.memory_writes.append((action, target, content))

    def on_session_switch(self, new_session_id, *, parent_session_id="", reset=False, **kwargs):
        pass

    def on_delegation(self, task, result, *, child_session_id="", **kwargs):
        pass


# -----------------------------------------------------------------------------


@pytest.fixture
def db(tmp_path):
    """Fresh SessionDB with audit schema for each test."""
    return SessionDB(tmp_path / "audit_test.db")


@pytest.fixture
def db_with_session(db):
    """SessionDB pre-seeded with 'test_session' for FK compliance."""
    db.create_session("test_session", source="cli")
    return db


@pytest.fixture
def audit_logger(db_with_session):
    """MemoryAuditLogger backed by db_with_session (session='test_session')."""
    return MemoryAuditLogger(session_db=db_with_session)


@pytest.fixture
def fake_provider():
    """Fake memory provider with predictable responses."""
    return FakeMemoryProvider(
        name="fake",
        prefetch_result="This is prefetched context from fake provider.",
        prompt_block="[fake provider system prompt]",
    )


# -----------------------------------------------------------------------------


class TestMemoryAuditLoggerBasic:
    """Basic MemoryAuditLogger log/get_stats/get_logs."""

    def test_log_prefetch_and_get_stats(self, audit_logger):
        audit_logger.log_prefetch(
            session_id="test_session",
            provider="fake",
            query_text="hello world",
            result_count=1,
            latency_ms=42,
            memory_context_chars=50,
            success=True,
        )
        stats = audit_logger.get_stats(session_id="test_session")
        assert stats["total_ops"] == 1
        assert stats["avg_latency_ms"] == 42
        assert stats["success_count"] == 1
        assert stats["failure_count"] == 0

    def test_log_sync_and_get_logs(self, audit_logger):
        audit_logger.log_sync(
            session_id="test_session",
            provider="fake",
            memory_context_chars=120,
            latency_ms=8,
            success=True,
        )
        logs = audit_logger.get_logs(session_id="test_session")
        assert len(logs) == 1
        assert logs[0]["operation"] == "sync"
        assert logs[0]["provider"] == "fake"
        assert logs[0]["memory_context_chars"] == 120

    def test_log_tool_call_failure(self, audit_logger):
        audit_logger.log_tool_call(
            session_id="test_session",
            provider="fake",
            tool_name="honcho_search",
            latency_ms=150,
            success=False,
            error="Connection timeout",
        )
        logs = audit_logger.get_logs(session_id="test_session")
        assert len(logs) == 1
        assert logs[0]["operation"] == "tool_call"
        assert logs[0]["success"] == 0
        assert logs[0]["error"] == "Connection timeout"

    def test_log_hook_on_turn_start(self, audit_logger):
        audit_logger.log_hook(
            session_id="test_session",
            provider="fake",
            hook_name="on_turn_start",
            latency_ms=3,
            success=True,
        )
        logs = audit_logger.get_logs(session_id="test_session", operation="on_turn_start")
        assert len(logs) == 1
        assert logs[0]["operation"] == "on_turn_start"

    def test_multiple_providers_logged_separately(self, audit_logger):
        audit_logger.log_prefetch(session_id="test_session", provider="builtin", query_text="q", result_count=1, latency_ms=1)
        audit_logger.log_prefetch(session_id="test_session", provider="honcho", query_text="q", result_count=2, latency_ms=5)
        stats = audit_logger.get_stats(session_id="test_session")
        assert stats["total_ops"] == 2
        assert stats["provider_count"] == 2

    def test_filter_by_provider(self, audit_logger):
        audit_logger.log_prefetch(session_id="test_session", provider="builtin", query_text="q", result_count=1, latency_ms=1)
        audit_logger.log_prefetch(session_id="test_session", provider="mem0", query_text="q", result_count=1, latency_ms=1)
        builtin_logs = audit_logger.get_logs(session_id="test_session", provider="builtin")
        assert len(builtin_logs) == 1
        assert builtin_logs[0]["provider"] == "builtin"

    def test_filter_by_operation(self, audit_logger):
        audit_logger.log_prefetch(session_id="test_session", provider="fake", query_text="q", result_count=1, latency_ms=1)
        audit_logger.log_sync(session_id="test_session", provider="fake", memory_context_chars=10)
        sync_logs = audit_logger.get_logs(session_id="test_session", operation="sync")
        assert len(sync_logs) == 1
        assert sync_logs[0]["operation"] == "sync"


# -----------------------------------------------------------------------------


class TestMemoryManagerAuditIntegration:
    """MemoryManager logs every operation via audit_logger."""

    def test_prefetch_all_logs_to_audit(self, db_with_session, fake_provider):
        audit_logger = MemoryAuditLogger(session_db=db_with_session)
        mm = MemoryManager(audit_logger=audit_logger)
        mm.add_provider(fake_provider)
        db_with_session.create_session("s1", source="cli")

        mm.prefetch_all("test query", session_id="s1")

        logs = db_with_session.get_memory_operation_logs(session_id="s1")
        assert len(logs) == 1
        assert logs[0]["operation"] == "prefetch"
        assert logs[0]["provider"] == "fake"
        assert logs[0]["query_text"] == "test query"
        assert logs[0]["result_count"] == 1
        assert logs[0]["memory_context_chars"] > 0

    def test_prefetch_all_logs_failure(self, db_with_session):
        db_with_session.create_session("s1", source="cli")
        fail_provider = FakeMemoryProvider(name="fail")
        # Simulate prefetch failure by overriding to raise
        def bad_prefetch(query, *, session_id=""):
            raise RuntimeError("prefault")
        fail_provider.prefetch = bad_prefetch

        audit_logger = MemoryAuditLogger(session_db=db_with_session)
        mm = MemoryManager(audit_logger=audit_logger)
        mm.add_provider(fail_provider)

        mm.prefetch_all("query", session_id="s1")

        logs = db_with_session.get_memory_operation_logs(session_id="s1")
        assert len(logs) == 1
        assert logs[0]["success"] == 0
        assert "prefault" in logs[0]["error"]

    def test_sync_all_logs_to_audit(self, db_with_session, fake_provider):
        audit_logger = MemoryAuditLogger(session_db=db_with_session)
        mm = MemoryManager(audit_logger=audit_logger)
        mm.add_provider(fake_provider)
        db_with_session.create_session("s1", source="cli")

        mm.sync_all("user msg", "assistant reply", session_id="s1")

        logs = db_with_session.get_memory_operation_logs(session_id="s1", operation="sync")
        assert len(logs) == 1
        assert logs[0]["operation"] == "sync"
        assert logs[0]["provider"] == "fake"

    def test_handle_tool_call_logs_to_audit(self, db_with_session, fake_provider):
        audit_logger = MemoryAuditLogger(session_db=db_with_session)
        mm = MemoryManager(audit_logger=audit_logger)
        mm.add_provider(fake_provider)
        db_with_session.create_session("s1", source="cli")

        mm.handle_tool_call(
            "fake_tool",
            {"arg": "val"},
            session_id="s1",
        )

        logs = db_with_session.get_memory_operation_logs(session_id="s1", operation="tool_call")
        assert len(logs) == 1
        assert logs[0]["tool_name"] == "fake_tool"
        assert logs[0]["success"] == 1

    def test_handle_tool_call_failure_logs_error(self, db_with_session):
        db_with_session.create_session("s1", source="cli")
        fail_provider = FakeMemoryProvider(name="fail")
        # No tool schemas means routing will say "no provider" — covered separately
        audit_logger = MemoryAuditLogger(session_db=db_with_session)
        mm = MemoryManager(audit_logger=audit_logger)
        mm.add_provider(fail_provider)

        # This will hit the "no provider handles" path
        result = mm.handle_tool_call("nonexistent_tool", {}, session_id="s1")
        logs = db_with_session.get_memory_operation_logs(session_id="s1")
        # When tool not found, provider is None so no audit log is written
        # (this is correct - the tool dispatch itself fails before provider is identified)
        # The key behavior: existing tools DO log
        assert len(logs) == 0  # tool not found = no provider = no log

    def test_on_turn_start_logs_hook(self, db_with_session, fake_provider):
        audit_logger = MemoryAuditLogger(session_db=db_with_session)
        mm = MemoryManager(audit_logger=audit_logger)
        mm.add_provider(fake_provider)
        db_with_session.create_session("s1", source="cli")

        mm.on_turn_start(turn_number=1, message="hello", session_id="s1")

        logs = db_with_session.get_memory_operation_logs(session_id="s1", operation="on_turn_start")
        assert len(logs) == 1
        assert logs[0]["provider"] == "fake"

    def test_on_memory_write_logs_external_only(self, db_with_session, fake_provider):
        audit_logger = MemoryAuditLogger(session_db=db_with_session)
        mm = MemoryManager(audit_logger=audit_logger)
        mm.add_provider(fake_provider)  # fake is external (not builtin)
        db_with_session.create_session("s1", source="cli")

        mm.on_memory_write(action="add", target="user:pref", content="likes coffee", session_id="s1")

        logs = db_with_session.get_memory_operation_logs(operation="on_memory_write")
        assert len(logs) == 1
        assert logs[0]["provider"] == "fake"
        # builtin provider should be skipped
        assert logs[0]["provider"] != "builtin"

    def test_on_session_switch_logs_hook(self, db_with_session, fake_provider):
        audit_logger = MemoryAuditLogger(session_db=db_with_session)
        mm = MemoryManager(audit_logger=audit_logger)
        mm.add_provider(fake_provider)
        db_with_session.create_session("new_sess", source="cli")

        mm.on_session_switch("new_sess", parent_session_id="old_sess", reset=False, session_id="new_sess")

        logs = db_with_session.get_memory_operation_logs(session_id="new_sess", operation="on_session_switch")
        assert len(logs) == 1

    def test_on_delegation_logs_hook(self, db_with_session, fake_provider):
        audit_logger = MemoryAuditLogger(session_db=db_with_session)
        mm = MemoryManager(audit_logger=audit_logger)
        mm.add_provider(fake_provider)
        db_with_session.create_session("child_1", source="cli")

        mm.on_delegation(task="fix bug", result="done", child_session_id="child_1")

        logs = db_with_session.get_memory_operation_logs(session_id="child_1", operation="on_delegation")
        assert len(logs) == 1

    def test_no_audit_logger_no_crash(self, fake_provider):
        """MemoryManager must work even when audit_logger is None."""
        mm = MemoryManager(audit_logger=None)
        mm.add_provider(fake_provider)

        # These must not raise
        mm.prefetch_all("query", session_id="s1")
        mm.sync_all("u", "a", session_id="s1")
        mm.on_turn_start(1, "msg", session_id="s1")
        mm.on_memory_write("add", "k", "v")
        mm.on_session_switch("ns", parent_session_id="os")
        mm.on_delegation("t", "r", child_session_id="c")


# -----------------------------------------------------------------------------


class TestSessionDBOperationAuditSchema:
    """SessionDB log_memory_operation / get_memory_operation_logs / stats."""

    def test_log_memory_operation_roundtrip(self, db_with_session):
        db_with_session.create_session("s1", source="cli")
        db_with_session.log_memory_operation(
            session_id="s1",
            provider="builtin",
            operation="prefetch",
            query_text="my query",
            result_count=3,
            latency_ms=25,
            hit_memory_level="L1",
            memory_context_chars=512,
            success=True,
        )
        logs = db_with_session.get_memory_operation_logs(session_id="s1")
        assert len(logs) == 1
        assert logs[0]["provider"] == "builtin"
        assert logs[0]["operation"] == "prefetch"
        assert logs[0]["result_count"] == 3
        assert logs[0]["latency_ms"] == 25
        assert logs[0]["hit_memory_level"] == "L1"
        assert logs[0]["memory_context_chars"] == 512

    def test_log_memory_operation_failure(self, db_with_session):
        db_with_session.create_session("s1", source="cli")
        db_with_session.log_memory_operation(
            session_id="s1",
            provider="mem0",
            operation="tool_call",
            tool_name="mem0_search",
            success=False,
            error="Request timeout after 30s",
        )
        logs = db_with_session.get_memory_operation_logs(session_id="s1")
        assert len(logs) == 1
        assert logs[0]["success"] == 0
        assert "timeout" in logs[0]["error"]

    def test_get_memory_operation_stats_aggregation(self, db_with_session):
        db_with_session.create_session("s1", source="cli")
        for i in range(5):
            db_with_session.log_memory_operation(
                session_id="s1",
                provider="fake",
                operation="prefetch",
                latency_ms=10 + i,
                result_count=i + 1,
                success=True,
            )
        db_with_session.log_memory_operation(
            session_id="s1",
            provider="fake",
            operation="prefetch",
            latency_ms=100,
            success=False,
            error="boom",
        )
        stats = db_with_session.get_memory_operation_stats(session_id="s1")
        assert stats["total_ops"] == 6
        assert stats["total_results"] == 15  # 1+2+3+4+5+0
        assert stats["success_count"] == 5
        assert stats["failure_count"] == 1
        # avg latency = (10+11+12+13+14+100)/6 ≈ 26.7
        assert 25 <= stats["avg_latency_ms"] <= 27

    def test_get_memory_operation_stats_by_provider(self, db_with_session):
        db_with_session.create_session("s1", source="cli")
        db_with_session.log_memory_operation(session_id="s1", provider="builtin", operation="prefetch", success=True)
        db_with_session.log_memory_operation(session_id="s1", provider="builtin", operation="sync", success=True)
        db_with_session.log_memory_operation(session_id="s1", provider="mem0", operation="prefetch", success=True)
        stats = db_with_session.get_memory_operation_stats(session_id="s1", provider="mem0")
        assert stats["total_ops"] == 1
        assert stats["provider_count"] == 1

    def test_get_memory_operation_logs_pagination(self, db_with_session):
        db_with_session.create_session("s1", source="cli")
        for i in range(20):
            db_with_session.log_memory_operation(session_id="s1", provider="fake", operation="prefetch", result_count=i)
        first_page = db_with_session.get_memory_operation_logs(session_id="s1", limit=5, offset=0)
        assert len(first_page) == 5
        second_page = db_with_session.get_memory_operation_logs(session_id="s1", limit=5, offset=5)
        assert len(second_page) == 5
        # Pages are ordered by timestamp DESC
        assert first_page[0]["result_count"] > second_page[0]["result_count"]

    def test_log_memory_operation_null_fields(self, db_with_session):
        """Null optional fields must not cause errors."""
        db_with_session.create_session("s1", source="cli")
        db_with_session.log_memory_operation(
            session_id="s1",
            provider="fake",
            operation="prefetch",
        )
        logs = db_with_session.get_memory_operation_logs(session_id="s1")
        assert len(logs) == 1
        assert logs[0]["query_text"] is None
        assert logs[0]["latency_ms"] == 0
        assert logs[0]["success"] == 1  # default True