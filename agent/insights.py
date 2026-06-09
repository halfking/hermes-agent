"""
Session Insights Engine for Hermes Agent.

Analyzes historical session data from the SQLite state database to produce
comprehensive usage insights — token consumption, cost estimates, tool usage
patterns, activity trends, model/platform breakdowns, and session metrics.

Inspired by Claude Code's /insights command, adapted for Hermes Agent's
multi-platform architecture with additional cost estimation and platform
breakdown capabilities.

M1-M5 Five-Dimensional Scoring:
- M1: Response Quality (响应质量) — Response accuracy, coherence, helpfulness
- M2: Context Understanding (上下文理解) — Relevance to user context and history
- M3: Task Completion (任务完成度) — Ability to complete user tasks effectively
- M4: Tool Usage Efficiency (工具使用效率) — Effective and appropriate tool usage
- M5: User Experience (用户体验) — Overall satisfaction and ease of interaction

Usage:
    from agent.insights import InsightsEngine
    engine = InsightsEngine(db)
    report = engine.generate(days=30)
    print(engine.format_terminal(report))

    # M1-M5 scoring
    scores = engine.compute_m1_m5_scores(session_id="xxx")
    print(engine.format_m1_m5_scores(scores))
"""

import json
import time
from collections import Counter, defaultdict
from datetime import datetime
from typing import Any, Dict, List, Optional

from agent.usage_pricing import (
    CanonicalUsage,
    estimate_usage_cost,
    format_duration_compact,
    has_known_pricing,
)




def _estimate_cost(
    session_or_model: Dict[str, Any] | str,
    input_tokens: int = 0,
    output_tokens: int = 0,
    *,
    cache_read_tokens: int = 0,
    cache_write_tokens: int = 0,
    provider: Optional[str] = None,
    base_url: Optional[str] = None,
) -> tuple[float, str]:
    """Estimate the USD cost for a session row or a model/token tuple."""
    if isinstance(session_or_model, dict):
        session = session_or_model
        model = session.get("model") or ""
        usage = CanonicalUsage(
            input_tokens=session.get("input_tokens") or 0,
            output_tokens=session.get("output_tokens") or 0,
            cache_read_tokens=session.get("cache_read_tokens") or 0,
            cache_write_tokens=session.get("cache_write_tokens") or 0,
        )
        provider = session.get("billing_provider")
        base_url = session.get("billing_base_url")
    else:
        model = session_or_model or ""
        usage = CanonicalUsage(
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            cache_read_tokens=cache_read_tokens,
            cache_write_tokens=cache_write_tokens,
        )
    result = estimate_usage_cost(
        model,
        usage,
        provider=provider,
        base_url=base_url,
    )
    return float(result.amount_usd or 0.0), result.status




def _bar_chart(values: List[int], max_width: int = 20) -> List[str]:
    """Create simple horizontal bar chart strings from values."""
    peak = max(values) if values else 1
    if peak == 0:
        return ["" for _ in values]
    return ["█" * max(1, int(v / peak * max_width)) if v > 0 else "" for v in values]


class InsightsEngine:
    """
    Analyzes session history and produces usage insights.

    Works directly with a SessionDB instance (or raw sqlite3 connection)
    to query session and message data.
    """

    def __init__(self, db):
        """
        Initialize with a SessionDB instance.

        Args:
            db: A SessionDB instance (from hermes_state.py)
        """
        self.db = db
        self._conn = db._conn

    def generate(self, days: int = 30, source: str = None) -> Dict[str, Any]:
        """
        Generate a complete insights report.

        Args:
            days: Number of days to look back (default: 30)
            source: Optional filter by source platform

        Returns:
            Dict with all computed insights
        """
        cutoff = time.time() - (days * 86400)

        # Gather raw data
        sessions = self._get_sessions(cutoff, source)
        tool_usage = self._get_tool_usage(cutoff, source)
        skill_usage = self._get_skill_usage(cutoff, source)
        message_stats = self._get_message_stats(cutoff, source)

        if not sessions:
            return {
                "days": days,
                "source_filter": source,
                "empty": True,
                "overview": {},
                "models": [],
                "platforms": [],
                "tools": [],
                "skills": {
                    "summary": {
                        "total_skill_loads": 0,
                        "total_skill_edits": 0,
                        "total_skill_actions": 0,
                        "distinct_skills_used": 0,
                    },
                    "top_skills": [],
                },
                "activity": {},
                "top_sessions": [],
            }

        # Compute insights
        overview = self._compute_overview(sessions, message_stats)
        models = self._compute_model_breakdown(sessions)
        platforms = self._compute_platform_breakdown(sessions)
        tools = self._compute_tool_breakdown(tool_usage)
        skills = self._compute_skill_breakdown(skill_usage)
        activity = self._compute_activity_patterns(sessions)
        top_sessions = self._compute_top_sessions(sessions)

        return {
            "days": days,
            "source_filter": source,
            "empty": False,
            "generated_at": time.time(),
            "overview": overview,
            "models": models,
            "platforms": platforms,
            "tools": tools,
            "skills": skills,
            "activity": activity,
            "top_sessions": top_sessions,
        }

    # =========================================================================
    # Data gathering (SQL queries)
    # =========================================================================

    # Columns we actually need (skip system_prompt, model_config blobs)
    _SESSION_COLS = ("id, source, model, started_at, ended_at, "
                     "message_count, tool_call_count, input_tokens, output_tokens, "
                     "cache_read_tokens, cache_write_tokens, billing_provider, "
                     "billing_base_url, billing_mode, estimated_cost_usd, "
                     "actual_cost_usd, cost_status, cost_source")

    # Pre-computed query strings — f-string evaluated once at class definition,
    # not at runtime, so no user-controlled value can alter the query structure.
    _GET_SESSIONS_WITH_SOURCE = (
        f"SELECT {_SESSION_COLS} FROM sessions"
        " WHERE started_at >= ? AND source = ?"
        " ORDER BY started_at DESC"
    )
    _GET_SESSIONS_ALL = (
        f"SELECT {_SESSION_COLS} FROM sessions"
        " WHERE started_at >= ?"
        " ORDER BY started_at DESC"
    )

    def _get_sessions(self, cutoff: float, source: str = None) -> List[Dict]:
        """Fetch sessions within the time window."""
        if source:
            cursor = self._conn.execute(self._GET_SESSIONS_WITH_SOURCE, (cutoff, source))
        else:
            cursor = self._conn.execute(self._GET_SESSIONS_ALL, (cutoff,))
        return [dict(row) for row in cursor.fetchall()]

    def _get_tool_usage(self, cutoff: float, source: str = None) -> List[Dict]:
        """Get tool call counts from messages.

        Uses two sources:
        1. tool_name column on 'tool' role messages (set by gateway)
        2. tool_calls JSON on 'assistant' role messages (covers CLI where
           tool_name is not populated on tool responses)
        """
        tool_counts = Counter()

        # Source 1: explicit tool_name on tool response messages
        if source:
            cursor = self._conn.execute(
                """SELECT m.tool_name, COUNT(*) as count
                   FROM messages m
                   JOIN sessions s ON s.id = m.session_id
                   WHERE s.started_at >= ? AND s.source = ?
                     AND m.role = 'tool' AND m.tool_name IS NOT NULL
                   GROUP BY m.tool_name
                   ORDER BY count DESC""",
                (cutoff, source),
            )
        else:
            cursor = self._conn.execute(
                """SELECT m.tool_name, COUNT(*) as count
                   FROM messages m
                   JOIN sessions s ON s.id = m.session_id
                   WHERE s.started_at >= ?
                     AND m.role = 'tool' AND m.tool_name IS NOT NULL
                   GROUP BY m.tool_name
                   ORDER BY count DESC""",
                (cutoff,),
            )
        for row in cursor.fetchall():
            tool_counts[row["tool_name"]] += row["count"]

        # Source 2: extract from tool_calls JSON on assistant messages
        # (covers CLI sessions where tool_name is NULL on tool responses)
        if source:
            cursor2 = self._conn.execute(
                """SELECT m.tool_calls
                   FROM messages m
                   JOIN sessions s ON s.id = m.session_id
                   WHERE s.started_at >= ? AND s.source = ?
                     AND m.role = 'assistant' AND m.tool_calls IS NOT NULL""",
                (cutoff, source),
            )
        else:
            cursor2 = self._conn.execute(
                """SELECT m.tool_calls
                   FROM messages m
                   JOIN sessions s ON s.id = m.session_id
                   WHERE s.started_at >= ?
                     AND m.role = 'assistant' AND m.tool_calls IS NOT NULL""",
                (cutoff,),
            )

        tool_calls_counts = Counter()
        for row in cursor2.fetchall():
            try:
                calls = row["tool_calls"]
                if isinstance(calls, str):
                    calls = json.loads(calls)
                if isinstance(calls, list):
                    for call in calls:
                        func = call.get("function", {}) if isinstance(call, dict) else {}
                        name = func.get("name")
                        if name:
                            tool_calls_counts[name] += 1
            except (json.JSONDecodeError, TypeError, AttributeError):
                continue

        # Merge: prefer tool_name source, supplement with tool_calls source
        # for tools not already counted
        if not tool_counts and tool_calls_counts:
            # No tool_name data at all — use tool_calls exclusively
            tool_counts = tool_calls_counts
        elif tool_counts and tool_calls_counts:
            # Both sources have data — use whichever has the higher count per tool
            # (they may overlap, so take the max to avoid double-counting)
            all_tools = set(tool_counts) | set(tool_calls_counts)
            merged = Counter()
            for tool in all_tools:
                merged[tool] = max(tool_counts.get(tool, 0), tool_calls_counts.get(tool, 0))
            tool_counts = merged

        # Convert to the expected format
        return [
            {"tool_name": name, "count": count}
            for name, count in tool_counts.most_common()
        ]

    def _get_skill_usage(self, cutoff: float, source: str = None) -> List[Dict]:
        """Extract per-skill usage from assistant tool calls."""
        skill_counts: Dict[str, Dict[str, Any]] = {}

        if source:
            cursor = self._conn.execute(
                """SELECT m.tool_calls, m.timestamp
                   FROM messages m
                   JOIN sessions s ON s.id = m.session_id
                   WHERE s.started_at >= ? AND s.source = ?
                     AND m.role = 'assistant' AND m.tool_calls IS NOT NULL""",
                (cutoff, source),
            )
        else:
            cursor = self._conn.execute(
                """SELECT m.tool_calls, m.timestamp
                   FROM messages m
                   JOIN sessions s ON s.id = m.session_id
                   WHERE s.started_at >= ?
                     AND m.role = 'assistant' AND m.tool_calls IS NOT NULL""",
                (cutoff,),
            )

        for row in cursor.fetchall():
            try:
                calls = row["tool_calls"]
                if isinstance(calls, str):
                    calls = json.loads(calls)
                if not isinstance(calls, list):
                    continue
            except (json.JSONDecodeError, TypeError):
                continue

            timestamp = row["timestamp"]
            for call in calls:
                if not isinstance(call, dict):
                    continue
                func = call.get("function", {})
                tool_name = func.get("name")
                if tool_name not in {"skill_view", "skill_manage"}:
                    continue

                args = func.get("arguments")
                if isinstance(args, str):
                    try:
                        args = json.loads(args)
                    except (json.JSONDecodeError, TypeError):
                        continue
                if not isinstance(args, dict):
                    continue

                skill_name = args.get("name")
                if not isinstance(skill_name, str) or not skill_name.strip():
                    continue

                entry = skill_counts.setdefault(
                    skill_name,
                    {
                        "skill": skill_name,
                        "view_count": 0,
                        "manage_count": 0,
                        "last_used_at": None,
                    },
                )
                if tool_name == "skill_view":
                    entry["view_count"] += 1
                else:
                    entry["manage_count"] += 1

                if timestamp is not None and (
                    entry["last_used_at"] is None or timestamp > entry["last_used_at"]
                ):
                    entry["last_used_at"] = timestamp

        return list(skill_counts.values())

    def _get_message_stats(self, cutoff: float, source: str = None) -> Dict:
        """Get aggregate message statistics."""
        if source:
            cursor = self._conn.execute(
                """SELECT
                     COUNT(*) as total_messages,
                     SUM(CASE WHEN m.role = 'user' THEN 1 ELSE 0 END) as user_messages,
                     SUM(CASE WHEN m.role = 'assistant' THEN 1 ELSE 0 END) as assistant_messages,
                     SUM(CASE WHEN m.role = 'tool' THEN 1 ELSE 0 END) as tool_messages
                   FROM messages m
                   JOIN sessions s ON s.id = m.session_id
                   WHERE s.started_at >= ? AND s.source = ?""",
                (cutoff, source),
            )
        else:
            cursor = self._conn.execute(
                """SELECT
                     COUNT(*) as total_messages,
                     SUM(CASE WHEN m.role = 'user' THEN 1 ELSE 0 END) as user_messages,
                     SUM(CASE WHEN m.role = 'assistant' THEN 1 ELSE 0 END) as assistant_messages,
                     SUM(CASE WHEN m.role = 'tool' THEN 1 ELSE 0 END) as tool_messages
                   FROM messages m
                   JOIN sessions s ON s.id = m.session_id
                   WHERE s.started_at >= ?""",
                (cutoff,),
            )
        row = cursor.fetchone()
        return dict(row) if row else {
            "total_messages": 0, "user_messages": 0,
            "assistant_messages": 0, "tool_messages": 0,
        }

    # =========================================================================
    # Computation
    # =========================================================================

    def _compute_overview(self, sessions: List[Dict], message_stats: Dict) -> Dict:
        """Compute high-level overview statistics."""
        total_input = sum(s.get("input_tokens") or 0 for s in sessions)
        total_output = sum(s.get("output_tokens") or 0 for s in sessions)
        total_cache_read = sum(s.get("cache_read_tokens") or 0 for s in sessions)
        total_cache_write = sum(s.get("cache_write_tokens") or 0 for s in sessions)
        total_tokens = total_input + total_output + total_cache_read + total_cache_write
        total_tool_calls = sum(s.get("tool_call_count") or 0 for s in sessions)
        total_messages = sum(s.get("message_count") or 0 for s in sessions)

        # Cost estimation (weighted by model)
        total_cost = 0.0
        actual_cost = 0.0
        models_with_pricing = set()
        models_without_pricing = set()
        unknown_cost_sessions = 0
        included_cost_sessions = 0
        for s in sessions:
            model = s.get("model") or ""
            estimated, status = _estimate_cost(s)
            total_cost += estimated
            actual_cost += s.get("actual_cost_usd") or 0.0
            display = model.split("/")[-1] if "/" in model else (model or "unknown")
            if status == "included":
                included_cost_sessions += 1
            elif status == "unknown":
                unknown_cost_sessions += 1
            if has_known_pricing(model, s.get("billing_provider"), s.get("billing_base_url")):
                models_with_pricing.add(display)
            else:
                models_without_pricing.add(display)

        # Session duration stats (guard against negative durations from clock drift)
        durations = []
        for s in sessions:
            start = s.get("started_at")
            end = s.get("ended_at")
            if start and end and end > start:
                durations.append(end - start)

        total_hours = sum(durations) / 3600 if durations else 0
        avg_duration = sum(durations) / len(durations) if durations else 0

        # Earliest and latest session
        started_timestamps = [s["started_at"] for s in sessions if s.get("started_at")]
        date_range_start = min(started_timestamps) if started_timestamps else None
        date_range_end = max(started_timestamps) if started_timestamps else None

        return {
            "total_sessions": len(sessions),
            "total_messages": total_messages,
            "total_tool_calls": total_tool_calls,
            "total_input_tokens": total_input,
            "total_output_tokens": total_output,
            "total_cache_read_tokens": total_cache_read,
            "total_cache_write_tokens": total_cache_write,
            "total_tokens": total_tokens,
            "estimated_cost": total_cost,
            "actual_cost": actual_cost,
            "total_hours": total_hours,
            "avg_session_duration": avg_duration,
            "avg_messages_per_session": total_messages / len(sessions) if sessions else 0,
            "avg_tokens_per_session": total_tokens / len(sessions) if sessions else 0,
            "user_messages": message_stats.get("user_messages") or 0,
            "assistant_messages": message_stats.get("assistant_messages") or 0,
            "tool_messages": message_stats.get("tool_messages") or 0,
            "date_range_start": date_range_start,
            "date_range_end": date_range_end,
            "models_with_pricing": sorted(models_with_pricing),
            "models_without_pricing": sorted(models_without_pricing),
            "unknown_cost_sessions": unknown_cost_sessions,
            "included_cost_sessions": included_cost_sessions,
        }

    def _compute_model_breakdown(self, sessions: List[Dict]) -> List[Dict]:
        """Break down usage by model."""
        model_data = defaultdict(lambda: {
            "sessions": 0, "input_tokens": 0, "output_tokens": 0,
            "cache_read_tokens": 0, "cache_write_tokens": 0,
            "total_tokens": 0, "tool_calls": 0, "cost": 0.0,
        })

        for s in sessions:
            model = s.get("model") or "unknown"
            # Normalize: strip provider prefix for display
            display_model = model.split("/")[-1] if "/" in model else model
            d = model_data[display_model]
            d["sessions"] += 1
            inp = s.get("input_tokens") or 0
            out = s.get("output_tokens") or 0
            cache_read = s.get("cache_read_tokens") or 0
            cache_write = s.get("cache_write_tokens") or 0
            d["input_tokens"] += inp
            d["output_tokens"] += out
            d["cache_read_tokens"] += cache_read
            d["cache_write_tokens"] += cache_write
            d["total_tokens"] += inp + out + cache_read + cache_write
            d["tool_calls"] += s.get("tool_call_count") or 0
            estimate, status = _estimate_cost(s)
            d["cost"] += estimate
            d["has_pricing"] = has_known_pricing(model, s.get("billing_provider"), s.get("billing_base_url"))
            d["cost_status"] = status

        result = [
            {"model": model, **data}
            for model, data in model_data.items()
        ]
        # Sort by tokens first, fall back to session count when tokens are 0
        result.sort(key=lambda x: (x["total_tokens"], x["sessions"]), reverse=True)
        return result

    def _compute_platform_breakdown(self, sessions: List[Dict]) -> List[Dict]:
        """Break down usage by platform/source."""
        platform_data = defaultdict(lambda: {
            "sessions": 0, "messages": 0, "input_tokens": 0,
            "output_tokens": 0, "cache_read_tokens": 0,
            "cache_write_tokens": 0, "total_tokens": 0, "tool_calls": 0,
        })

        for s in sessions:
            source = s.get("source") or "unknown"
            d = platform_data[source]
            d["sessions"] += 1
            d["messages"] += s.get("message_count") or 0
            inp = s.get("input_tokens") or 0
            out = s.get("output_tokens") or 0
            cache_read = s.get("cache_read_tokens") or 0
            cache_write = s.get("cache_write_tokens") or 0
            d["input_tokens"] += inp
            d["output_tokens"] += out
            d["cache_read_tokens"] += cache_read
            d["cache_write_tokens"] += cache_write
            d["total_tokens"] += inp + out + cache_read + cache_write
            d["tool_calls"] += s.get("tool_call_count") or 0

        result = [
            {"platform": platform, **data}
            for platform, data in platform_data.items()
        ]
        result.sort(key=lambda x: x["sessions"], reverse=True)
        return result

    def _compute_tool_breakdown(self, tool_usage: List[Dict]) -> List[Dict]:
        """Process tool usage data into a ranked list with percentages."""
        total_calls = sum(t["count"] for t in tool_usage) if tool_usage else 0
        result = []
        for t in tool_usage:
            pct = (t["count"] / total_calls * 100) if total_calls else 0
            result.append({
                "tool": t["tool_name"],
                "count": t["count"],
                "percentage": pct,
            })
        return result

    def _compute_skill_breakdown(self, skill_usage: List[Dict]) -> Dict[str, Any]:
        """Process per-skill usage into summary + ranked list."""
        total_skill_loads = sum(s["view_count"] for s in skill_usage) if skill_usage else 0
        total_skill_edits = sum(s["manage_count"] for s in skill_usage) if skill_usage else 0
        total_skill_actions = total_skill_loads + total_skill_edits

        top_skills = []
        for skill in skill_usage:
            total_count = skill["view_count"] + skill["manage_count"]
            percentage = (total_count / total_skill_actions * 100) if total_skill_actions else 0
            top_skills.append({
                "skill": skill["skill"],
                "view_count": skill["view_count"],
                "manage_count": skill["manage_count"],
                "total_count": total_count,
                "percentage": percentage,
                "last_used_at": skill.get("last_used_at"),
            })

        top_skills.sort(
            key=lambda s: (
                s["total_count"],
                s["view_count"],
                s["manage_count"],
                s["last_used_at"] or 0,
                s["skill"],
            ),
            reverse=True,
        )

        return {
            "summary": {
                "total_skill_loads": total_skill_loads,
                "total_skill_edits": total_skill_edits,
                "total_skill_actions": total_skill_actions,
                "distinct_skills_used": len(skill_usage),
            },
            "top_skills": top_skills,
        }

    def _compute_activity_patterns(self, sessions: List[Dict]) -> Dict:
        """Analyze activity patterns by day of week and hour."""
        day_counts = Counter()  # 0=Monday ... 6=Sunday
        hour_counts = Counter()
        daily_counts = Counter()  # date string -> count

        for s in sessions:
            ts = s.get("started_at")
            if not ts:
                continue
            dt = datetime.fromtimestamp(ts)
            day_counts[dt.weekday()] += 1
            hour_counts[dt.hour] += 1
            daily_counts[dt.strftime("%Y-%m-%d")] += 1

        day_names = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
        day_breakdown = [
            {"day": day_names[i], "count": day_counts.get(i, 0)}
            for i in range(7)
        ]

        hour_breakdown = [
            {"hour": i, "count": hour_counts.get(i, 0)}
            for i in range(24)
        ]

        # Busiest day and hour
        busiest_day = max(day_breakdown, key=lambda x: x["count"]) if day_breakdown else None
        busiest_hour = max(hour_breakdown, key=lambda x: x["count"]) if hour_breakdown else None

        # Active days (days with at least one session)
        active_days = len(daily_counts)

        # Streak calculation
        if daily_counts:
            all_dates = sorted(daily_counts.keys())
            current_streak = 1
            max_streak = 1
            for i in range(1, len(all_dates)):
                d1 = datetime.strptime(all_dates[i - 1], "%Y-%m-%d")
                d2 = datetime.strptime(all_dates[i], "%Y-%m-%d")
                if (d2 - d1).days == 1:
                    current_streak += 1
                    max_streak = max(max_streak, current_streak)
                else:
                    current_streak = 1
        else:
            max_streak = 0

        return {
            "by_day": day_breakdown,
            "by_hour": hour_breakdown,
            "busiest_day": busiest_day,
            "busiest_hour": busiest_hour,
            "active_days": active_days,
            "max_streak": max_streak,
        }

    def _compute_top_sessions(self, sessions: List[Dict]) -> List[Dict]:
        """Find notable sessions (longest, most messages, most tokens)."""
        top = []

        # Longest by duration
        sessions_with_duration = [
            s for s in sessions
            if s.get("started_at") and s.get("ended_at")
        ]
        if sessions_with_duration:
            longest = max(
                sessions_with_duration,
                key=lambda s: (s["ended_at"] - s["started_at"]),
            )
            dur = longest["ended_at"] - longest["started_at"]
            top.append({
                "label": "Longest session",
                "session_id": longest["id"][:16],
                "value": format_duration_compact(dur),
                "date": datetime.fromtimestamp(longest["started_at"]).strftime("%b %d"),
            })

        # Most messages
        most_msgs = max(sessions, key=lambda s: s.get("message_count") or 0)
        if (most_msgs.get("message_count") or 0) > 0:
            top.append({
                "label": "Most messages",
                "session_id": most_msgs["id"][:16],
                "value": f"{most_msgs['message_count']} msgs",
                "date": datetime.fromtimestamp(most_msgs["started_at"]).strftime("%b %d") if most_msgs.get("started_at") else "?",
            })

        # Most tokens
        most_tokens = max(
            sessions,
            key=lambda s: (s.get("input_tokens") or 0) + (s.get("output_tokens") or 0),
        )
        token_total = (most_tokens.get("input_tokens") or 0) + (most_tokens.get("output_tokens") or 0)
        if token_total > 0:
            top.append({
                "label": "Most tokens",
                "session_id": most_tokens["id"][:16],
                "value": f"{token_total:,} tokens",
                "date": datetime.fromtimestamp(most_tokens["started_at"]).strftime("%b %d") if most_tokens.get("started_at") else "?",
            })

        # Most tool calls
        most_tools = max(sessions, key=lambda s: s.get("tool_call_count") or 0)
        if (most_tools.get("tool_call_count") or 0) > 0:
            top.append({
                "label": "Most tool calls",
                "session_id": most_tools["id"][:16],
                "value": f"{most_tools['tool_call_count']} calls",
                "date": datetime.fromtimestamp(most_tools["started_at"]).strftime("%b %d") if most_tools.get("started_at") else "?",
            })

        return top

    # =========================================================================
    # Formatting
    # =========================================================================

    def format_terminal(self, report: Dict) -> str:
        """Format the insights report for terminal display (CLI)."""
        if report.get("empty"):
            days = report.get("days", 30)
            src = f" (source: {report['source_filter']})" if report.get("source_filter") else ""
            return f"  No sessions found in the last {days} days{src}."

        lines = []
        o = report["overview"]
        days = report["days"]
        src_filter = report.get("source_filter")

        # Header
        lines.append("")
        lines.append("  ╔══════════════════════════════════════════════════════════╗")
        lines.append("  ║                    📊 Hermes Insights                    ║")
        period_label = f"Last {days} days"
        if src_filter:
            period_label += f" ({src_filter})"
        padding = 58 - len(period_label) - 2
        left_pad = padding // 2
        right_pad = padding - left_pad
        lines.append(f"  ║{' ' * left_pad} {period_label} {' ' * right_pad}║")
        lines.append("  ╚══════════════════════════════════════════════════════════╝")
        lines.append("")

        # Date range
        if o.get("date_range_start") and o.get("date_range_end"):
            start_str = datetime.fromtimestamp(o["date_range_start"]).strftime("%b %d, %Y")
            end_str = datetime.fromtimestamp(o["date_range_end"]).strftime("%b %d, %Y")
            lines.append(f"  Period: {start_str} — {end_str}")
            lines.append("")

        # Overview
        lines.append("  📋 Overview")
        lines.append("  " + "─" * 56)
        lines.append(f"  Sessions:          {o['total_sessions']:<12}  Messages:        {o['total_messages']:,}")
        lines.append(f"  Tool calls:        {o['total_tool_calls']:<12,}  User messages:   {o['user_messages']:,}")
        lines.append(f"  Input tokens:      {o['total_input_tokens']:<12,}  Output tokens:   {o['total_output_tokens']:,}")
        lines.append(f"  Total tokens:      {o['total_tokens']:,}")
        if o["total_hours"] > 0:
            lines.append(f"  Active time:       ~{format_duration_compact(o['total_hours'] * 3600):<11}  Avg session:     ~{format_duration_compact(o['avg_session_duration'])}")
        lines.append(f"  Avg msgs/session:  {o['avg_messages_per_session']:.1f}")
        lines.append("")

        # Model breakdown
        if report["models"]:
            lines.append("  🤖 Models Used")
            lines.append("  " + "─" * 56)
            lines.append(f"  {'Model':<30} {'Sessions':>8} {'Tokens':>12}")
            for m in report["models"]:
                model_name = m["model"][:28]
                lines.append(f"  {model_name:<30} {m['sessions']:>8} {m['total_tokens']:>12,}")
            lines.append("")

        # Platform breakdown
        if len(report["platforms"]) > 1 or (report["platforms"] and report["platforms"][0]["platform"] != "cli"):
            lines.append("  📱 Platforms")
            lines.append("  " + "─" * 56)
            lines.append(f"  {'Platform':<14} {'Sessions':>8} {'Messages':>10} {'Tokens':>14}")
            for p in report["platforms"]:
                lines.append(f"  {p['platform']:<14} {p['sessions']:>8} {p['messages']:>10,} {p['total_tokens']:>14,}")
            lines.append("")

        # Tool usage
        if report["tools"]:
            lines.append("  🔧 Top Tools")
            lines.append("  " + "─" * 56)
            lines.append(f"  {'Tool':<28} {'Calls':>8} {'%':>8}")
            for t in report["tools"][:15]:  # Top 15
                lines.append(f"  {t['tool']:<28} {t['count']:>8,} {t['percentage']:>7.1f}%")
            if len(report["tools"]) > 15:
                lines.append(f"  ... and {len(report['tools']) - 15} more tools")
            lines.append("")

        # Skill usage
        skills = report.get("skills", {})
        top_skills = skills.get("top_skills", [])
        if top_skills:
            lines.append("  🧠 Top Skills")
            lines.append("  " + "─" * 56)
            lines.append(f"  {'Skill':<28} {'Loads':>7} {'Edits':>7} {'Last used':>11}")
            for skill in top_skills[:10]:
                last_used = "—"
                if skill.get("last_used_at"):
                    last_used = datetime.fromtimestamp(skill["last_used_at"]).strftime("%b %d")
                lines.append(
                    f"  {skill['skill'][:28]:<28} {skill['view_count']:>7,} {skill['manage_count']:>7,} {last_used:>11}"
                )
            summary = skills.get("summary", {})
            lines.append(
                f"  Distinct skills: {summary.get('distinct_skills_used', 0)}  "
                f"Loads: {summary.get('total_skill_loads', 0):,}  "
                f"Edits: {summary.get('total_skill_edits', 0):,}"
            )
            lines.append("")

        # Activity patterns
        act = report.get("activity", {})
        if act.get("by_day"):
            lines.append("  📅 Activity Patterns")
            lines.append("  " + "─" * 56)

            # Day of week chart
            day_values = [d["count"] for d in act["by_day"]]
            bars = _bar_chart(day_values, max_width=15)
            for i, d in enumerate(act["by_day"]):
                bar = bars[i]
                lines.append(f"  {d['day']}  {bar:<15} {d['count']}")

            lines.append("")

            # Peak hours (show top 5 busiest hours)
            busy_hours = sorted(act["by_hour"], key=lambda x: x["count"], reverse=True)
            busy_hours = [h for h in busy_hours if h["count"] > 0][:5]
            if busy_hours:
                hour_strs = []
                for h in busy_hours:
                    hr = h["hour"]
                    ampm = "AM" if hr < 12 else "PM"
                    display_hr = hr % 12 or 12
                    hour_strs.append(f"{display_hr}{ampm} ({h['count']})")
                lines.append(f"  Peak hours: {', '.join(hour_strs)}")

            if act.get("active_days"):
                lines.append(f"  Active days: {act['active_days']}")
            if act.get("max_streak") and act["max_streak"] > 1:
                lines.append(f"  Best streak: {act['max_streak']} consecutive days")
            lines.append("")

        # Notable sessions
        if report.get("top_sessions"):
            lines.append("  🏆 Notable Sessions")
            lines.append("  " + "─" * 56)
            for ts in report["top_sessions"]:
                lines.append(f"  {ts['label']:<20} {ts['value']:<18} ({ts['date']}, {ts['session_id']})")
            lines.append("")

        return "\n".join(lines)

    def format_gateway(self, report: Dict) -> str:
        """Format the insights report for gateway/messaging (shorter)."""
        if report.get("empty"):
            days = report.get("days", 30)
            return f"No sessions found in the last {days} days."

        lines = []
        o = report["overview"]
        days = report["days"]

        lines.append(f"📊 **Hermes Insights** — Last {days} days\n")

        # Overview
        lines.append(f"**Sessions:** {o['total_sessions']} | **Messages:** {o['total_messages']:,} | **Tool calls:** {o['total_tool_calls']:,}")
        lines.append(f"**Tokens:** {o['total_tokens']:,} (in: {o['total_input_tokens']:,} / out: {o['total_output_tokens']:,})")
        if o["total_hours"] > 0:
            lines.append(f"**Active time:** ~{format_duration_compact(o['total_hours'] * 3600)} | **Avg session:** ~{format_duration_compact(o['avg_session_duration'])}")
        lines.append("")

        # Models (top 5)
        if report["models"]:
            lines.append("**🤖 Models:**")
            for m in report["models"][:5]:
                lines.append(f"  {m['model'][:25]} — {m['sessions']} sessions, {m['total_tokens']:,} tokens")
            lines.append("")

        # Platforms (if multi-platform)
        if len(report["platforms"]) > 1:
            lines.append("**📱 Platforms:**")
            for p in report["platforms"]:
                lines.append(f"  {p['platform']} — {p['sessions']} sessions, {p['messages']:,} msgs")
            lines.append("")

        # Tools (top 8)
        if report["tools"]:
            lines.append("**🔧 Top Tools:**")
            for t in report["tools"][:8]:
                lines.append(f"  {t['tool']} — {t['count']:,} calls ({t['percentage']:.1f}%)")
            lines.append("")

        skills = report.get("skills", {})
        if skills.get("top_skills"):
            lines.append("**🧠 Top Skills:**")
            for skill in skills["top_skills"][:5]:
                suffix = ""
                if skill.get("last_used_at"):
                    suffix = f", last used {datetime.fromtimestamp(skill['last_used_at']).strftime('%b %d')}"
                lines.append(
                    f"  {skill['skill']} — {skill['view_count']:,} loads, {skill['manage_count']:,} edits{suffix}"
                )
            lines.append("")

        # Activity summary
        act = report.get("activity", {})
        if act.get("busiest_day") and act.get("busiest_hour"):
            hr = act["busiest_hour"]["hour"]
            ampm = "AM" if hr < 12 else "PM"
            display_hr = hr % 12 or 12
            lines.append(f"**📅 Busiest:** {act['busiest_day']['day']}s ({act['busiest_day']['count']} sessions), {display_hr}{ampm} ({act['busiest_hour']['count']} sessions)")
            if act.get("active_days"):
                lines.append(f"**Active days:** {act['active_days']}", )
            if act.get("max_streak", 0) > 1:
                lines.append(f"**Best streak:** {act['max_streak']} consecutive days")

        return "\n".join(lines)

    # =========================================================================
    # M1-M5 Five-Dimensional Scoring
    # =========================================================================

    # M1-M5 score weights for composite calculation
    M1_M5_WEIGHTS = {
        "m1": 0.25,  # Response Quality
        "m2": 0.20,  # Context Understanding
        "m3": 0.25,  # Task Completion
        "m4": 0.15,  # Tool Usage Efficiency
        "m5": 0.15,  # User Experience
    }

    # Score thresholds for quality levels
    SCORE_THRESHOLDS = {
        "excellent": 85,
        "good": 70,
        "fair": 50,
        "needs_improvement": 0,
    }

    def compute_m1_m5_scores(
        self,
        session_id: str = None,
        user_id: str = None,
        cutoff: float = None,
        days: int = 30,
    ) -> Dict[str, Any]:
        """Compute M1-M5 five-dimensional scores for sessions.

        M1-M5 Dimensions:
        - M1 (Response Quality): Based on response coherence, accuracy, and helpfulness
        - M2 (Context Understanding): Based on relevance to user history and context
        - M3 (Task Completion): Based on successful task completion metrics
        - M4 (Tool Usage Efficiency): Based on tool usage patterns and effectiveness
        - M5 (User Experience): Based on user satisfaction indicators

        Args:
            session_id: Compute scores for a specific session
            user_id: Compute scores for all sessions of a user
            cutoff: Only include data after this timestamp
            days: Number of days to look back (used if cutoff is None)

        Returns:
            Dict with M1-M5 scores, composite score, and quality level.
        """
        if cutoff is None:
            cutoff = time.time() - (days * 86400)

        # Get sessions for scoring
        if session_id:
            sessions = self._get_sessions(cutoff, source=None)
            sessions = [s for s in sessions if s["id"] == session_id]
        elif user_id:
            sessions = self._get_sessions(cutoff, source=None)
            sessions = [s for s in sessions if s.get("user_id") == user_id]
        else:
            sessions = self._get_sessions(cutoff, source=None)

        if not sessions:
            return {
                "empty": True,
                "session_id": session_id,
                "user_id": user_id,
                "m1": None,
                "m2": None,
                "m3": None,
                "m4": None,
                "m5": None,
                "composite_score": None,
                "quality_level": None,
                "total_sessions": 0,
            }

        # Compute individual dimension scores
        m1_scores = self._compute_m1_response_quality(sessions)
        m2_scores = self._compute_m2_context_understanding(sessions)
        m3_scores = self._compute_m3_task_completion(sessions)
        m4_scores = self._compute_m4_tool_efficiency(sessions)
        m5_scores = self._compute_m5_user_experience(sessions)

        # Compute composite score
        composite = self._compute_composite_score(
            m1_scores["avg"], m2_scores["avg"], m3_scores["avg"],
            m4_scores["avg"], m5_scores["avg"]
        )

        # Determine quality level
        quality_level = self._get_quality_level(composite)

        return {
            "empty": False,
            "session_id": session_id,
            "user_id": user_id,
            "m1": {
                "score": round(m1_scores["avg"], 2),
                "level": self._get_quality_level(m1_scores["avg"]),
                "factors": m1_scores.get("factors", {}),
            },
            "m2": {
                "score": round(m2_scores["avg"], 2),
                "level": self._get_quality_level(m2_scores["avg"]),
                "factors": m2_scores.get("factors", {}),
            },
            "m3": {
                "score": round(m3_scores["avg"], 2),
                "level": self._get_quality_level(m3_scores["avg"]),
                "factors": m3_scores.get("factors", {}),
            },
            "m4": {
                "score": round(m4_scores["avg"], 2),
                "level": self._get_quality_level(m4_scores["avg"]),
                "factors": m4_scores.get("factors", {}),
            },
            "m5": {
                "score": round(m5_scores["avg"], 2),
                "level": self._get_quality_level(m5_scores["avg"]),
                "factors": m5_scores.get("factors", {}),
            },
            "composite_score": round(composite, 2),
            "quality_level": quality_level,
            "total_sessions": len(sessions),
            "weights": self.M1_M5_WEIGHTS,
        }

    def _compute_m1_response_quality(self, sessions: List[Dict]) -> Dict[str, Any]:
        """Compute M1 Response Quality score.

        Factors:
        - Response coherence (message length variance)
        - Token efficiency (output tokens per response)
        - Reasoning presence (when appropriate)
        """
        factors = {"coherence": 0, "efficiency": 0, "reasoning": 0}

        if not sessions:
            return {"avg": 0, "factors": factors}

        total_score = 0.0
        count = 0

        for session in sessions:
            output_tokens = session.get("output_tokens") or 0
            message_count = session.get("message_count") or 0

            # Coherence: reasonable output length per message
            if message_count > 0:
                avg_output = output_tokens / message_count
                if 50 <= avg_output <= 2000:
                    factors["coherence"] += 80
                elif avg_output < 50:
                    factors["coherence"] += 50
                else:
                    factors["coherence"] += 70

            # Efficiency: good token usage
            if output_tokens > 0:
                if 100 <= output_tokens <= 50000:
                    factors["efficiency"] += 85
                else:
                    factors["efficiency"] += 65

            # Reasoning presence indicator (based on reasoning_tokens)
            reasoning_tokens = session.get("reasoning_tokens") or 0
            if reasoning_tokens > 0:
                factors["reasoning"] += 75
            else:
                factors["reasoning"] += 60

            # Session-level score (average of factors)
            session_score = (factors["coherence"] + factors["efficiency"] + factors["reasoning"]) / 3
            total_score += session_score
            count += 1

        avg = total_score / count if count > 0 else 0
        return {"avg": avg, "factors": factors}

    def _compute_m2_context_understanding(self, sessions: List[Dict]) -> Dict[str, Any]:
        """Compute M2 Context Understanding score.

        Factors:
        - Session continuity (parent_session_id relationships)
        - Message relevance (message count as proxy)
        - Multi-turn depth
        """
        factors = {"continuity": 0, "relevance": 0, "depth": 0}

        if not sessions:
            return {"avg": 0, "factors": factors}

        total_score = 0.0
        count = 0

        for session in sessions:
            message_count = session.get("message_count") or 0
            has_parent = session.get("parent_session_id") is not None

            # Continuity: sessions with history show better context retention
            if has_parent:
                factors["continuity"] += 85
            else:
                factors["continuity"] += 70

            # Relevance: sufficient message exchange indicates engagement
            if message_count >= 5:
                factors["relevance"] += 85
            elif message_count >= 2:
                factors["relevance"] += 70
            else:
                factors["relevance"] += 50

            # Depth: more messages often means deeper context understanding
            if message_count >= 10:
                factors["depth"] += 85
            elif message_count >= 5:
                factors["depth"] += 75
            else:
                factors["depth"] += 60

            session_score = (factors["continuity"] + factors["relevance"] + factors["depth"]) / 3
            total_score += session_score
            count += 1

        avg = total_score / count if count > 0 else 0
        return {"avg": avg, "factors": factors}

    def _compute_m3_task_completion(self, sessions: List[Dict]) -> Dict[str, Any]:
        """Compute M3 Task Completion score.

        Factors:
        - Session completion rate
        - Tool call effectiveness (tool_call_count > 0 indicates active problem-solving)
        - End reason analysis
        """
        factors = {"completion": 0, "effectiveness": 0, "resolution": 0}

        if not sessions:
            return {"avg": 0, "factors": factors}

        total_score = 0.0
        count = 0

        for session in sessions:
            tool_call_count = session.get("tool_call_count") or 0
            ended_at = session.get("ended_at")
            end_reason = session.get("end_reason")

            # Completion: session was properly ended
            if ended_at:
                factors["completion"] += 85
            else:
                factors["completion"] += 50

            # Effectiveness: tool usage indicates active task engagement
            if tool_call_count >= 5:
                factors["effectiveness"] += 85
            elif tool_call_count >= 1:
                factors["effectiveness"] += 75
            else:
                factors["effectiveness"] += 60

            # Resolution: analyze end reason
            if end_reason in ("user_exit", "completed", "done"):
                factors["resolution"] += 90
            elif end_reason in ("timeout", "max_iterations"):
                factors["resolution"] += 60
            elif end_reason in ("error", "failed"):
                factors["resolution"] += 40
            else:
                factors["resolution"] += 70

            session_score = (factors["completion"] + factors["effectiveness"] + factors["resolution"]) / 3
            total_score += session_score
            count += 1

        avg = total_score / count if count > 0 else 0
        return {"avg": avg, "factors": factors}

    def _compute_m4_tool_efficiency(self, sessions: List[Dict]) -> Dict[str, Any]:
        """Compute M4 Tool Usage Efficiency score.

        Factors:
        - Tool call density (tool calls per message)
        - Tool variety (diversity of tools used)
        - Success rate proxy
        """
        factors = {"density": 0, "variety": 0, "success_rate": 0}

        if not sessions:
            return {"avg": 0, "factors": factors}

        # Get tool usage data for scoring
        cutoff = min(s.get("started_at", 0) for s in sessions) if sessions else 0
        tool_usage = self._get_tool_usage(cutoff) if sessions else []
        tool_counts = {t["tool_name"]: t["count"] for t in tool_usage}

        total_score = 0.0
        count = 0

        for session in sessions:
            tool_call_count = session.get("tool_call_count") or 0
            message_count = session.get("message_count") or 1

            # Density: ratio of tool calls to messages
            density = tool_call_count / message_count if message_count > 0 else 0
            if 0.1 <= density <= 0.5:
                factors["density"] += 85
            elif density > 0.5:
                factors["density"] += 70
            else:
                factors["density"] += 60

            # Variety: number of different tool types used
            session_tools = [t for t in tool_usage if tool_counts.get(t["tool_name"], 0) > 0]
            tool_variety = len(session_tools)
            if tool_variety >= 5:
                factors["variety"] += 85
            elif tool_variety >= 3:
                factors["variety"] += 75
            elif tool_variety >= 1:
                factors["variety"] += 65
            else:
                factors["variety"] += 50

            # Success rate proxy: tool calls present suggest problem-solving activity
            if tool_call_count > 0:
                factors["success_rate"] += 80
            else:
                factors["success_rate"] += 50

            session_score = (factors["density"] + factors["variety"] + factors["success_rate"]) / 3
            total_score += session_score
            count += 1

        avg = total_score / count if count > 0 else 0
        return {"avg": avg, "factors": factors}

    def _compute_m5_user_experience(self, sessions: List[Dict]) -> Dict[str, Any]:
        """Compute M5 User Experience score.

        Factors:
        - Session duration (longer engaged sessions often indicate satisfaction)
        - Return rate (multiple sessions per user)
        - Communication efficiency
        """
        factors = {"engagement": 0, "retention": 0, "efficiency": 0}

        if not sessions:
            return {"avg": 0, "factors": factors}

        # Group sessions by user for retention scoring
        user_sessions: Dict[str, List[Dict]] = defaultdict(list)
        for session in sessions:
            user_id = session.get("user_id") or "anonymous"
            user_sessions[user_id].append(session)

        total_score = 0.0
        count = 0

        for session in sessions:
            started_at = session.get("started_at") or 0
            ended_at = session.get("ended_at") or started_at
            duration = ended_at - started_at if ended_at > started_at else 0
            message_count = session.get("message_count") or 0
            user_id = session.get("user_id") or "anonymous"

            # Engagement: reasonable session duration (30s to 2h)
            if 30 <= duration <= 7200:
                factors["engagement"] += 85
            elif duration > 7200:
                factors["engagement"] += 75
            else:
                factors["engagement"] += 60

            # Retention: user has multiple sessions
            user_session_count = len(user_sessions.get(user_id, []))
            if user_session_count >= 3:
                factors["retention"] += 85
            elif user_session_count >= 2:
                factors["retention"] += 75
            else:
                factors["retention"] += 65

            # Efficiency: good user-assistant message ratio
            if message_count >= 5:
                factors["efficiency"] += 80
            elif message_count >= 2:
                factors["efficiency"] += 70
            else:
                factors["efficiency"] += 60

            session_score = (factors["engagement"] + factors["retention"] + factors["efficiency"]) / 3
            total_score += session_score
            count += 1

        avg = total_score / count if count > 0 else 0
        return {"avg": avg, "factors": factors}

    def _compute_composite_score(
        self,
        m1: float,
        m2: float,
        m3: float,
        m4: float,
        m5: float,
    ) -> float:
        """Compute weighted composite score from M1-M5 dimensions.

        Uses predefined weights from M1_M5_WEIGHTS.
        """
        weights = self.M1_M5_WEIGHTS
        composite = (
            m1 * weights["m1"] +
            m2 * weights["m2"] +
            m3 * weights["m3"] +
            m4 * weights["m4"] +
            m5 * weights["m5"]
        )
        return composite

    def _get_quality_level(self, score: float) -> str:
        """Get quality level label based on score.

        Args:
            score: Numeric score (0-100)

        Returns:
            Quality level string: 'excellent', 'good', 'fair', or 'needs_improvement'
        """
        if score is None or score < 0:
            return "unknown"
        if score >= self.SCORE_THRESHOLDS["excellent"]:
            return "excellent"
        elif score >= self.SCORE_THRESHOLDS["good"]:
            return "good"
        elif score >= self.SCORE_THRESHOLDS["fair"]:
            return "fair"
        else:
            return "needs_improvement"

    def format_m1_m5_scores(self, scores: Dict) -> str:
        """Format M1-M5 scores for terminal display.

        Args:
            scores: Dict from compute_m1_m5_scores()

        Returns:
            Formatted string for display.
        """
        if scores.get("empty"):
            return "  No session data available for scoring."

        lines = []
        lines.append("")
        lines.append("  ╔══════════════════════════════════════════════════════════╗")
        lines.append("  ║              📊 M1-M5 Five-Dimensional Scores           ║")
        lines.append("  ╚══════════════════════════════════════════════════════════╝")
        lines.append("")

        # Quality level indicator
        level = scores.get("quality_level", "unknown")
        level_emoji = {
            "excellent": "🌟",
            "good": "✅",
            "fair": "⚠️",
            "needs_improvement": "❌",
            "unknown": "❓",
        }.get(level, "❓")
        lines.append(f"  Overall Quality: {level_emoji} {level.upper()}")
        lines.append(f"  Composite Score: {scores.get('composite_score', 'N/A')}/100")
        lines.append("")

        # Individual dimensions
        dimensions = [
            ("m1", "M1 Response Quality", "Response accuracy and coherence"),
            ("m2", "M2 Context Understanding", "Relevance to user context"),
            ("m3", "M3 Task Completion", "Task completion effectiveness"),
            ("m4", "M4 Tool Efficiency", "Effective tool usage"),
            ("m5", "M5 User Experience", "Overall user satisfaction"),
        ]

        for dim_id, dim_name, dim_desc in dimensions:
            dim_data = scores.get(dim_id, {})
            score = dim_data.get("score", "N/A")
            level = dim_data.get("level", "unknown")
            weight = scores.get("weights", {}).get(dim_id, 0) * 100

            bar = "█" * max(1, int(score / 5)) if isinstance(score, (int, float)) else "?"
            lines.append(f"  {dim_name} ({dim_desc})")
            lines.append(f"  {bar:<20} {score}/100 (weight: {weight:.0f}%, level: {level})")
            lines.append("")

        # Session count
        total = scores.get("total_sessions", 0)
        lines.append(f"  Sessions analyzed: {total}")

        return "\n".join(lines)

    def format_m1_m5_gateway(self, scores: Dict) -> str:
        """Format M1-M5 scores for gateway/messaging (shorter).

        Args:
            scores: Dict from compute_m1_m5_scores()

        Returns:
            Formatted string for messaging platforms.
        """
        if scores.get("empty"):
            return "No session data available for M1-M5 scoring."

        lines = []
        lines.append("📊 **M1-M5 Five-Dimensional Scores**\n")

        level = scores.get("quality_level", "unknown")
        level_emoji = {
            "excellent": "🌟",
            "good": "✅",
            "fair": "⚠️",
            "needs_improvement": "❌",
            "unknown": "❓",
        }.get(level, "❓")

        composite = scores.get("composite_score", "N/A")
        lines.append(f"**Overall:** {level_emoji} {level.upper()} ({composite}/100)\n")

        # Compact format for each dimension
        dims = []
        for dim_id in ["m1", "m2", "m3", "m4", "m5"]:
            dim_data = scores.get(dim_id, {})
            score = dim_data.get("score", "N/A")
            if isinstance(score, (int, float)):
                dims.append(f"{dim_id.upper()}: {score:.0f}")
            else:
                dims.append(f"{dim_id.upper()}: {score}")

        lines.append("Dimensions: " + " | ".join(dims))

        return "\n".join(lines)
