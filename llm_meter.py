"""Price every Claude call at Anthropic API rates and report what it cost.

llm_backend.complete() calls record() once for each billed response. The report then shows the cost
at API rates, by feature and by day, and a 30-day projection at the run-rate so far.

Two rules shape this file:

  - The meter must never get in the way of a call. record() catches every error and returns, so a
    broken meter loses one row and the caller still gets its answer. The lost row is printed to
    stderr, because a meter that fails in silence looks like a cheap month.
  - A price is never guessed. A model that is not in PRICES stays unpriced. It is counted, named in
    the report and left out of every cost figure, and the report says so.

Cost is worked out when the report runs and is not stored. The date the report prints is therefore
true for every row, and a model added to PRICES later gets priced for its earlier calls too.

Setting:

  LLM_METER_DB : path of the SQLite file. Default: llm_usage.db next to this file.

Command line:

  python llm_meter.py report
  python llm_meter.py start-window --days 14
"""
from __future__ import annotations

import argparse
import contextlib
import os
import pathlib
import sqlite3
import sys
import threading
import time

# Read from the page below on this date. Prices change, so check the page before you rely on them.
PRICES_AS_OF = "2026-11-04"
PRICES_SOURCE = "https://platform.claude.com/docs/en/about-claude/pricing"

# Cache writes and cache reads are priced as multiples of the model's input price.
CACHE_WRITE_5M_MULT = 1.25  # a write to the 5-minute cache
CACHE_WRITE_1H_MULT = 2.0   # a write to the 1-hour cache
CACHE_READ_MULT = 0.1       # a cache read, unless the model sets its own cache_read_mult below

# USD per million tokens, for standard requests on the Claude API.
#   in, out         : input and output price
#   cache_read_mult : this model's cache read multiple, where it differs from CACHE_READ_MULT
#   long_prompt     : higher in and out prices for a request whose prompt is over over_tokens
#
# Older models have a dated ID and a short alias, and both are listed because both can be sent.
# Models the API has retired are left out, because a request to one fails, so they show as unpriced.
# Same for any model the pricing page does not list.
PRICES = {
    "claude-fable-5-1": {"in": 10.0, "out": 50.0, "cache_read_mult": 0.025},
    "claude-mythos-5-1": {"in": 10.0, "out": 50.0, "cache_read_mult": 0.025},
    "claude-fable-5": {"in": 10.0, "out": 50.0},
    "claude-mythos-5": {"in": 10.0, "out": 50.0},
    "claude-opus-5-5": {"in": 4.0, "out": 20.0, "cache_read_mult": 0.05},
    "claude-opus-5": {"in": 5.0, "out": 25.0},
    "claude-opus-4-8": {"in": 5.0, "out": 25.0},
    "claude-opus-4-7": {"in": 5.0, "out": 25.0},
    "claude-opus-4-6": {"in": 5.0, "out": 25.0},
    "claude-opus-4-5-20251101": {"in": 5.0, "out": 25.0},
    "claude-opus-4-5": {"in": 5.0, "out": 25.0},
    "claude-sonnet-5-5": {"in": 2.0, "out": 10.0, "cache_read_mult": 0.05},
    "claude-sonnet-5": {"in": 2.0, "out": 10.0},
    "claude-sonnet-4-6": {"in": 3.0, "out": 15.0},
    "claude-sonnet-4-5-20250929": {"in": 3.0, "out": 15.0},
    "claude-sonnet-4-5": {"in": 3.0, "out": 15.0},
    "claude-haiku-5-5": {
        "in": 0.10,
        "out": 0.50,
        "long_prompt": {"over_tokens": 100_000, "in": 0.50, "out": 2.50},
    },
    "claude-haiku-4-5-20251001": {"in": 1.0, "out": 5.0},
    "claude-haiku-4-5": {"in": 1.0, "out": 5.0},
}

DEFAULT_WINDOW_DAYS = 14

_ensured_paths: set = set()
_ensure_lock = threading.Lock()


def _warn(message: str) -> None:
    """Print to stderr. Guarded, because stderr can be closed in a program with no console."""
    try:
        print("llm_meter:", message, file=sys.stderr)
    except Exception:
        pass


def _db_path() -> str:
    return os.environ.get("LLM_METER_DB") or str(pathlib.Path(__file__).resolve().parent / "llm_usage.db")


def _conn() -> sqlite3.Connection:
    c = sqlite3.connect(_db_path())
    c.row_factory = sqlite3.Row
    return c


def _ensure() -> None:
    """Create the tables if absent. Runs once per database path and never raises.

    Lazy, so a process can write a row without any start-up step having run first."""
    path = _db_path()
    if path in _ensured_paths:
        return
    with _ensure_lock:
        if path in _ensured_paths:
            return
        try:
            with contextlib.closing(_conn()) as c:
                c.executescript(
                    """
                    CREATE TABLE IF NOT EXISTS meta(key TEXT PRIMARY KEY, value TEXT);
                    CREATE TABLE IF NOT EXISTS llm_usage(
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        ts INTEGER,
                        feature TEXT,
                        backend TEXT,
                        model TEXT,
                        input_tokens INTEGER,
                        output_tokens INTEGER,
                        cache_read INTEGER,
                        cache_creation INTEGER,
                        cache_creation_1h INTEGER);
                    """
                )
                c.commit()
            _ensured_paths.add(path)
        except Exception as e:
            # Left unmarked, so a later call tries again.
            _warn(f"could not create the tables: {type(e).__name__}: {e}")


def price(model: str, input_tokens: int, output_tokens: int, cache_read: int = 0,
          cache_creation: int = 0, cache_creation_1h: int = 0) -> float | None:
    """Dollar cost of one call at API rates, or None when the model is not in PRICES.

    input_tokens is the uncached input only, which is how the API reports it. cache_creation is
    tokens written to the 5-minute cache and cache_creation_1h is tokens written to the 1-hour cache.

    None is deliberate. A cost of 0.0 for an unknown model would read as a free call."""
    p = PRICES.get(model)
    if p is None:
        return None
    in_price, out_price = p["in"], p["out"]
    tier = p.get("long_prompt")
    # The prompt length that picks the price counts every input token, including the cached ones.
    if tier and input_tokens + cache_read + cache_creation + cache_creation_1h > tier["over_tokens"]:
        in_price, out_price = tier["in"], tier["out"]
    in_rate = in_price / 1_000_000.0
    out_rate = out_price / 1_000_000.0
    return (input_tokens * in_rate
            + output_tokens * out_rate
            + cache_read * in_rate * p.get("cache_read_mult", CACHE_READ_MULT)
            + cache_creation * in_rate * CACHE_WRITE_5M_MULT
            + cache_creation_1h * in_rate * CACHE_WRITE_1H_MULT)


def record(feature: str, backend: str, model: str, usage: dict) -> None:
    """Write one row for one billed response. Never raises.

    usage is {input_tokens, output_tokens, cache_read, cache_creation, cache_creation_1h}. A missing
    key counts as 0."""
    try:
        _ensure()
        values = [int(usage.get(key, 0) or 0) for key in
                  ("input_tokens", "output_tokens", "cache_read", "cache_creation", "cache_creation_1h")]
        with contextlib.closing(_conn()) as c:
            c.execute(
                "INSERT INTO llm_usage(ts,feature,backend,model,input_tokens,output_tokens,"
                "cache_read,cache_creation,cache_creation_1h) VALUES(?,?,?,?,?,?,?,?,?)",
                (int(time.time()), feature, backend, model, *values),
            )
            c.commit()
    except Exception as e:
        _warn(f"one call was not recorded: {type(e).__name__}: {e}")


# The measurement window: a start date and a target length, so a run can be measured on its own.

def _meta_get(key: str):
    try:
        with contextlib.closing(_conn()) as c:
            r = c.execute("SELECT value FROM meta WHERE key=?", (key,)).fetchone()
        return r["value"] if r else None
    except Exception:
        return None


def _meta_set(key: str, value: str) -> None:
    _ensure()
    with contextlib.closing(_conn()) as c:
        c.execute(
            "INSERT INTO meta(key,value) VALUES(?,?) ON CONFLICT(key) DO UPDATE SET value=excluded.value",
            (key, value),
        )
        c.commit()


def start_window(days: int = DEFAULT_WINDOW_DAYS) -> None:
    """Start a measurement window now. Earlier rows stay in the file but fall outside the report."""
    _meta_set("cost_window_start", str(int(time.time())))
    _meta_set("cost_window_days", str(int(days)))


def window_state() -> dict | None:
    """The active window as {start_ts, target_days, day_n, elapsed_days}, or None if none started."""
    start = _meta_get("cost_window_start")
    if not start:
        return None
    try:
        start_ts = int(start)
    except ValueError:
        return None
    target_days = int(_meta_get("cost_window_days") or DEFAULT_WINDOW_DAYS)
    elapsed = max(0.0, (time.time() - start_ts) / 86400.0)
    return {
        "start_ts": start_ts,
        "target_days": target_days,
        "day_n": int(elapsed) + 1,  # day 1 is the first 24 hours
        "elapsed_days": elapsed,
    }


def _calls(n: int) -> str:
    return f"{n:,} call" if n == 1 else f"{n:,} calls"


def _bucket_line(bucket: dict) -> str:
    """One report line. An unpriced call is marked here too, or its line reads as a free call."""
    line = f"{_calls(bucket['calls'])}, ${bucket['cost']:,.6f}"
    if bucket["unpriced_calls"]:
        line += f" ({bucket['unpriced_calls']:,} UNPRICED)"
    return line


def _add_call(bucket: dict, row, cost) -> None:
    bucket["calls"] += 1
    bucket["input"] += row["input_tokens"]
    bucket["output"] += row["output_tokens"]
    if cost is None:
        bucket["unpriced_calls"] += 1
    else:
        bucket["cost"] += cost


def summary() -> dict:
    """Totals for the active window, or for all rows if no window was started.

    Never raises. A read failure sets "error", so a report can say the figures are missing instead
    of showing a cost of zero."""
    out = {
        "prices_as_of": PRICES_AS_OF, "prices_source": PRICES_SOURCE,
        "error": None, "window": None, "rows": 0,
        "total_cost": 0.0, "total_input": 0, "total_output": 0,
        "total_cache_read": 0, "total_cache_write": 0,
        "per_feature": [], "per_day": [], "projected_monthly": 0.0,
        "unpriced_calls": 0, "unpriced_models": [],
    }
    try:
        _ensure()
        win = window_state()
        out["window"] = win
        since = win["start_ts"] if win else 0
        with contextlib.closing(_conn()) as c:
            rows = c.execute(
                "SELECT ts,feature,model,input_tokens,output_tokens,cache_read,cache_creation,"
                "cache_creation_1h FROM llm_usage WHERE ts>=?",
                (since,),
            ).fetchall()
        if not rows:
            return out

        features: dict = {}
        days: dict = {}
        unpriced: dict = {}
        for r in rows:
            cost = price(r["model"], r["input_tokens"], r["output_tokens"], r["cache_read"],
                         r["cache_creation"], r["cache_creation_1h"])
            name = r["feature"] or "other"
            day = time.strftime("%Y-%m-%d", time.localtime(r["ts"]))
            new_bucket = {"calls": 0, "input": 0, "output": 0, "cost": 0.0, "unpriced_calls": 0}
            _add_call(features.setdefault(name, {"feature": name, **new_bucket}), r, cost)
            _add_call(days.setdefault(day, {"day": day, **new_bucket}), r, cost)
            out["total_input"] += r["input_tokens"]
            out["total_output"] += r["output_tokens"]
            out["total_cache_read"] += r["cache_read"]
            out["total_cache_write"] += r["cache_creation"] + r["cache_creation_1h"]
            if cost is None:
                out["unpriced_calls"] += 1
                _add_call(unpriced.setdefault(r["model"], {"model": r["model"], **new_bucket}), r, cost)
            else:
                out["total_cost"] += cost

        out["rows"] = len(rows)
        out["per_feature"] = sorted(features.values(), key=lambda x: x["cost"], reverse=True)
        out["per_day"] = sorted(days.values(), key=lambda x: x["day"])
        out["unpriced_models"] = sorted(unpriced.values(), key=lambda x: x["calls"], reverse=True)

        # The run-rate so far, scaled to 30 days. The quarter-day floor stops the first hour of a
        # window from projecting an absurd figure.
        elapsed = win["elapsed_days"] if win else max(1.0, len(out["per_day"]))
        out["projected_monthly"] = (out["total_cost"] / max(elapsed, 0.25)) * 30.0
        return out
    except Exception as e:
        out["error"] = f"{type(e).__name__}: {e}"
        return out


def report() -> str:
    """The summary as plain text. Prints the date of the prices and any unpriced calls."""
    s = summary()
    lines = [
        "LLM cost report",
        f"Prices as of {s['prices_as_of']}, from {s['prices_source']}",
        "Check that page before you rely on these figures. Prices change.",
    ]
    if s["error"]:
        lines.append(f"The meter could not read its database, so there are no figures: {s['error']}")
        return "\n".join(lines)

    win = s["window"]
    if win:
        started = time.strftime("%Y-%m-%d", time.localtime(win["start_ts"]))
        lines.append(f"Window: day {win['day_n']} of {win['target_days']}, started {started}")
    else:
        lines.append("Window: none started, so this covers every recorded call")
    if not s["rows"]:
        lines.append("No calls recorded yet.")
        return "\n".join(lines)

    gap = " (leaves out the unpriced calls listed below)" if s["unpriced_calls"] else ""
    lines += [
        "",
        f"Calls: {s['rows']:,}",
        f"Input tokens: {s['total_input']:,}",
        f"Output tokens: {s['total_output']:,}",
        f"Cache read tokens: {s['total_cache_read']:,}",
        f"Cache write tokens: {s['total_cache_write']:,}",
        f"Cost at API rates: ${s['total_cost']:,.6f}{gap}",
        f"Projected 30 days at this rate: ${s['projected_monthly']:,.2f}{gap}",
        "",
        "By feature",
    ]
    for f in s["per_feature"]:
        lines.append(f"  {f['feature']}: {_bucket_line(f)}")
    lines += ["", "By day"]
    for d in s["per_day"]:
        lines.append(f"  {d['day']}: {_bucket_line(d)}")
    if s["unpriced_calls"]:
        lines += ["", f"UNPRICED: {_calls(s['unpriced_calls'])} not in any cost figure above."]
        for m in s["unpriced_models"]:
            lines.append(f"  {m['model']}: {_calls(m['calls'])}, {m['input']:,} input tokens, "
                         f"{m['output']:,} output tokens")
        lines.append("Add the model to PRICES, using the vendor's published price.")
    return "\n".join(lines)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Report the cost of recorded Claude calls.")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("report", help="print the cost report")
    window = commands.add_parser("start-window", help="start a new measurement window now")
    window.add_argument("--days", type=int, default=DEFAULT_WINDOW_DAYS, help="target length in days")
    args = parser.parse_args(argv)
    if args.command == "start-window":
        start_window(args.days)
        print(f"Window started, target {args.days} days.")
        return 0
    print(report())
    return 1 if summary()["error"] else 0


if __name__ == "__main__":
    sys.exit(main())
