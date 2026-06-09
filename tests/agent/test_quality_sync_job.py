"""Tests for agent/quality_sync_job.py."""

import pytest
from unittest.mock import MagicMock, patch
from agent.quality_sync_job import run


class TestRun:
    def test_skips_when_session_db_not_found(self):
        """No SessionDB file → skip."""
        with patch.dict("os.environ", {"ACC_DATABASE_URL": "postgresql://u:p@h/acc_db"}):
            with patch("os.path.exists", return_value=False):
                result = run(lookback_days=7)
        assert result["skipped"] is True
        assert "not found" in result["reason"].lower()

    def test_dry_run_returns_would_sync(self):
        mock_db = MagicMock()
        mock_db.get_recent_sessions.return_value = [
            {"session_id": "s1", "user_id": "u1"},
        ]
        mock_metrics = MagicMock()
        mock_metrics.total_score = 75.0

        with patch.dict("os.environ", {"ACC_DATABASE_URL": "postgresql://u:p@h/db"}):
            with patch("os.path.exists", return_value=True):
                with patch("agent.quality_sync_job.SessionDB", return_value=mock_db):
                    with patch("agent.quality_sync_job.compute_session_metrics", return_value=mock_metrics):
                        result = run(lookback_days=7, dry_run=True)

        assert result.get("dry_run") is True
        assert result["would_sync"] == 1
        assert result["sessions"] == 1

    def test_empty_session_list(self):
        mock_db = MagicMock()
        mock_db.get_recent_sessions.return_value = []

        with patch.dict("os.environ", {"ACC_DATABASE_URL": "postgresql://u:p@h/db"}):
            with patch("os.path.exists", return_value=True):
                with patch("agent.quality_sync_job.SessionDB", return_value=mock_db):
                    result = run(lookback_days=7)

        assert result["skipped"] is False
        assert result["synced"] == 0
        assert result["sessions"] == 0