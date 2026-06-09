#!/usr/bin/env python3
"""CLI for syncing Hermes quality scores to ACC PostgreSQL.

Usage:
    python -m agent.acc_sync_cli                   # sync last 7 days
    python -m agent.acc_sync_cli --lookback 30    # sync last 30 days
    python -m agent.acc_sync_cli --session-id S1  # sync one specific session
    python -m agent.acc_sync_cli --dry-run         # show what would be synced

Environment:
    ACC_DATABASE_URL   PostgreSQL DSN (required for actual sync)
    ACC_AGENT_ID       Agent identity (default: hermes-default)
    HERMES_STATE_DB    Path to hermes_state.db (default: from config)
"""

import argparse
import logging
import os
import sys

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from agent.acc_sync import (
    ACCSyncer,
    compute_session_metrics,
    sync_all_pending,
)
from hermes_state import SessionDB

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [acc_sync] %(levelname)s: %(message)s",
)
logger = logging.getLogger(__name__)


def main():
    parser = argparse.ArgumentParser(description="Sync Hermes quality scores to ACC")
    parser.add_argument("--lookback", type=int, default=7,
                        help="Days to look back (default: 7)")
    parser.add_argument("--session-id", type=str, default=None,
                        help="Sync one specific session (overrides --lookback)")
    parser.add_argument("--dry-run", action="store_true",
                        help="Show what would be synced without connecting to ACC")
    parser.add_argument("--hermes-state-db", type=str, default=None,
                        help="Path to hermes_state.db")
    parser.add_argument("--agent-id", type=str, default=None,
                        help="Agent identity (overrides ACC_AGENT_ID env var)")
    args = parser.parse_args()

    # Resolve SessionDB path
    db_path = args.hermes_state_db or os.environ.get("HERMES_STATE_DB", "")
    if not db_path:
        # Try default locations
        default_paths = [
            os.path.expanduser("~/.hermes/state.db"),
            os.path.expanduser("~/.hermes/state/hermes_state.db"),
        ]
        for p in default_paths:
            if os.path.exists(p):
                db_path = p
                break

    if not db_path or not os.path.exists(db_path):
        logger.error("hermes_state.db not found. Set HERMES_STATE_DB or --hermes-state-db")
        sys.exit(1)

    session_db = SessionDB(db_path)
    agent_id = args.agent_id or os.environ.get("ACC_AGENT_ID", "hermes-default")
    database_url = os.environ.get("ACC_DATABASE_URL", "")

    if args.session_id:
        # Sync one specific session
        session_row = session_db.get_session(args.session_id)
        if not session_row:
            logger.error("Session not found: %s", args.session_id)
            sys.exit(1)

        metrics = compute_session_metrics(session_db, args.session_id, agent_id=agent_id)
        print(f"[DRY RUN] Would sync session {args.session_id}:")
        print(f"  total_turns={metrics.total_turns}, total_tools={metrics.total_tools}")
        print(f"  M1={metrics.m1_m5.m1:.1f}, M2={metrics.m1_m5.m2:.1f}, M3={metrics.m1_m5.m3:.1f}, "
              f"M4={metrics.m1_m5.m4:.1f}, M5={metrics.m1_m5.m5:.1f}")
        print(f"  total_score={metrics.m1_m5.total:.1f} ({metrics.m1_m5.bucket})")

        if not args.dry_run and database_url:
            with ACCSyncer(database_url=database_url, agent_id=agent_id) as syncer:
                ok = syncer.upsert_session(metrics)
                logger.info("Upsert %s → %s", args.session_id, "OK" if ok else "FAILED")
        elif not database_url:
            logger.warning("ACC_DATABASE_URL not set, skipping actual sync (dry-run mode implied)")
    else:
        # Sync all recent sessions
        if args.dry_run:
            logger.info("DRY RUN: would sync sessions from last %d days", args.lookback)

        if not database_url:
            logger.warning("ACC_DATABASE_URL not set — skipping actual ACC sync")
            sessions = session_db.get_recent_sessions(limit=100)
            logger.info("Found %d recent sessions (use --dry-run to list them)", len(sessions))
            for s in sessions[:10]:
                print(f"  {s['id']} | {s.get('title', '(no title)')}")
            return

        count = sync_all_pending(session_db, agent_id=agent_id, lookback_days=args.lookback)
        logger.info("Synced %d sessions to ACC", count)


if __name__ == "__main__":
    main()