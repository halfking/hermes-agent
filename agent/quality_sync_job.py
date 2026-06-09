#!/usr/bin/env python3
"""Sync agent quality scores from Hermes SessionDB to ACC PostgreSQL.

This script is designed to run as a Hermes cron job. It reads M1-M5 quality
scores from the local Hermes SessionDB (SQLite) and upserts them into the
ACC PostgreSQL agent_metrics table.

Usage
-----
    # One-shot sync (last 7 days, all agents)
    python -m agent.quality_sync_job

    # Dry run
    python -m agent.quality_sync_job --dry-run

    # Sync last 30 days for a specific agent
    python -m agent.quality_sync_job --lookback 30 --agent-id my-agent

    # As a Hermes cron job (registered via hermes cronjob create):
    hermes cronjob create \
        --name "quality-sync" \
        --prompt "Run: python -m agent.quality_sync_job" \
        --schedule "0 6 * * *" \
        --deliver origin \
        --skills cronjob,agent-quality

Environment
-----------
    ACC_DATABASE_URL   PostgreSQL connection string (e.g.
                        postgresql://user:pass@host:5432/acc)
                        If not set, sync is skipped (no-op).
    HERMES_HOME        Path to Hermes home (default: ~/.hermes).
    LOG_LEVEL          INFO (default) or DEBUG.
"""

import logging
import os
import sys
import textwrap
from datetime import datetime, timedelta
from typing import Optional

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from agent.acc_sync import ACCSyncer, ACCSyncError, compute_session_metrics
from hermes_state import SessionDB

# ── Logging ───────────────────────────────────────────────────────────────────

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
log = logging.getLogger("quality_sync_job")


# ── Main logic ────────────────────────────────────────────────────────────────

def run(
    *,
    lookback_days: int = 7,
    agent_id: Optional[str] = None,
    dry_run: bool = False,
) -> dict:
    """Sync quality scores for sessions in the last `lookback_days` days.

    Returns a summary dict with synced/failed counts.
    """
    acc_db_url = os.environ.get("ACC_DATABASE_URL", "")
    if not acc_db_url:
        # Default: 184 PostgreSQL, acc_db database (not acc!)
        acc_db_url = "postgresql://kxuser:184_stock_pass_change_me@14.103.112.184:5432/acc_db"

    hermes_home = os.environ.get("HERMES_HOME", os.path.expanduser("~/.hermes"))
    db_path = os.path.join(hermes_home, "hermes_state.db")

    if not os.path.exists(db_path):
        log.warning("Hermes SessionDB not found at %s — skipping sync.", db_path)
        return {"skipped": True, "reason": f"SessionDB not found: {db_path}"}

    session_db = SessionDB(db_path)
    syncer = ACCSyncer(database_url=acc_db_url, agent_id=agent_id or "")

    cutoff = datetime.now() - timedelta(days=lookback_days)
    sessions = session_db.get_recent_sessions(lookback_days=lookback_days)

    if not sessions:
        log.info("No sessions found in the last %d days — nothing to sync.", lookback_days)
        return {"skipped": False, "synced": 0, "failed": 0, "sessions": 0}

    log.info(
        "Syncing quality scores for %d sessions (last %d days, agent=%s, dry_run=%s)",
        len(sessions), lookback_days, agent_id or "all", dry_run,
    )

    results = []
    for session in sessions:
        sid = session.get("session_id") or session.get("id")
        if not sid:
            continue
        try:
            metrics = compute_session_metrics(session_db, sid)
            results.append((sid, metrics, None))
        except Exception as exc:
            log.warning("Failed to compute metrics for session %s: %s", sid, exc)
            results.append((sid, None, exc))

    to_sync = [(sid, m) for sid, m, _ in results if m is not None]
    if not to_sync:
        log.info("No session metrics computed successfully — nothing to upsert.")
        return {"skipped": False, "synced": 0, "failed": len(results), "sessions": len(sessions)}

    if dry_run:
        log.info(
            "[DRY RUN] Would upsert %d sessions to ACC PostgreSQL: %s",
            len(to_sync),
            [(sid, m.total_score) for sid, m in to_sync],
        )
        return {
            "skipped": False, "dry_run": True,
            "would_sync": len(to_sync),
            "sessions": len(sessions),
        }

    try:
        count = syncer.upsert_batch(to_sync)
        failed = sum(1 for _, _, e in results if e is not None)
        log.info("Successfully synced %d sessions to ACC (failed=%d).", count, failed)
        return {"synced": count, "failed": failed, "sessions": len(sessions)}
    except ACCSyncError as exc:
        log.error("ACCSyncer.upsert_batch failed: %s", exc)
        return {"error": str(exc), "sessions": len(sessions)}


# ── CLI entry point ────────────────────────────────────────────────────────────

def main() -> int:
    import argparse

    parser = argparse.ArgumentParser(
        description="Sync Hermes agent quality scores to ACC PostgreSQL.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=textwrap.dedent("""\
            Examples:
              python -m agent.quality_sync_job                     # last 7 days
              python -m agent.quality_sync_job --lookback 30       # last 30 days
              python -m agent.quality_sync_job --agent-id my-agent  # specific agent
              python -m agent.quality_sync_job --dry-run           # preview only
            """),
    )
    parser.add_argument(
        "--lookback", "-l",
        type=int, default=7,
        help="Number of past days to sync (default: 7)",
    )
    parser.add_argument(
        "--agent-id", "-a",
        type=str, default=None,
        help="Agent ID to scope sync (default: all agents)",
    )
    parser.add_argument(
        "--dry-run", "-n",
        action="store_true",
        help="Compute metrics but skip the actual PostgreSQL upsert",
    )
    parser.add_argument(
        "--verbose", "-v",
        action="store_const", dest="log_level",
        const=logging.DEBUG, default=logging.INFO,
        help="Enable debug logging",
    )

    args = parser.parse_args()
    logging.getLogger().setLevel(args.log_level)

    result = run(
        lookback_days=args.lookback,
        agent_id=args.agent_id,
        dry_run=args.dry_run,
    )

    if result.get("skipped"):
        log.info("Sync skipped: %s", result.get("reason", "unknown"))
        return 0
    if result.get("dry_run"):
        log.info("Dry run complete.")
        return 0
    if "error" in result:
        log.error("Sync failed: %s", result["error"])
        return 1

    log.info(
        "Done — synced=%d failed=%d sessions=%d",
        result.get("synced", 0),
        result.get("failed", 0),
        result.get("sessions", 0),
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())