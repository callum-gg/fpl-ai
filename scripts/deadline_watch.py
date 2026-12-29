"""Cloud watchdog gate: is this wake a check slot, and has the PC produced a team?

The routine wakes at fixed UTC slots (cron "7 7,11,15,21 * * *") because a routine cannot
move its own schedule. This decides, statelessly, which wake does what:

- check: the first slot at or after the PC's run + 3h
- last:  the last slot at least 2h before the deadline (a reminder, or the last alarm)

PC run time (Europe/London): 18:00 the day before the deadline, or 08:00 on deadline day
when the deadline is 15:00 or later. The same rule is in the PC runner,
%LOCALAPPDATA%\\FPL\\deadline\\deadline_prep.py; change both together.

    python3 scripts/deadline_watch.py <status_json_url> [--at 2026-12-04T21:07:00Z]

The team itself is in state.json, beside status.json: the app publishes every run there, so a
recent team counts even when the deadline task is what failed.

Prints one JSON object. Stdlib only.
"""

from __future__ import annotations

import json
import sys
import urllib.request
from datetime import datetime, timedelta, timezone
from zoneinfo import ZoneInfo

LONDON = ZoneInfo("Europe/London")
SLOTS_UTC = [(7, 7), (11, 7), (15, 7), (21, 7)]  # keep in step with the routine's cron
# A routine fires a few minutes late at most; this window attributes a run to its slot.
EARLY, LATE = timedelta(minutes=20), timedelta(minutes=100)
TEAM_MAX_AGE = timedelta(hours=24)


def fetch(url: str):
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0", "Cache-Control": "no-cache"})
    with urllib.request.urlopen(req, timeout=30) as r:
        return json.load(r)


def pc_run(deadline: datetime) -> datetime:
    d = deadline.astimezone(LONDON)
    if d.hour >= 15:
        return d.replace(hour=8, minute=0, second=0, microsecond=0)
    return (d - timedelta(days=1)).replace(hour=18, minute=0, second=0, microsecond=0)


def slots(start: datetime, days: int = 3):
    day = start.astimezone(timezone.utc).replace(hour=0, minute=0, second=0, microsecond=0)
    for i in range(-1, days):
        for h, m in SLOTS_UTC:
            yield day + timedelta(days=i, hours=h, minutes=m)


def roles(deadline: datetime, now: datetime) -> tuple[list[str], dict]:
    check_at = pc_run(deadline) + timedelta(hours=3)
    check_slot = next(s for s in slots(check_at) if s >= check_at)
    last_slot = max(s for s in slots(deadline - timedelta(days=2))
                    if s <= deadline - timedelta(hours=2))
    if check_slot >= deadline:
        check_slot = last_slot
    current = next((s for s in slots(now) if s - EARLY <= now <= s + LATE), None)
    out = []
    if current is not None and current == check_slot:
        out.append("check")
    if current is not None and current == last_slot:
        out.append("last")
    return out, {"pc_run_uk": pc_run(deadline).strftime("%a %d %b %H:%M"),
                 "check_slot_utc": check_slot.isoformat(), "last_slot_utc": last_slot.isoformat()}


def with_team(status: dict, state: dict, gw: int, now: datetime) -> dict:
    """The deadline task's status, with the app's team if there is a recent one for this week."""
    made = [v["generated_at"] for v in state.get("variants", [])[:1]] if state.get("gw") == gw else []
    if not made or now - datetime.fromisoformat(made[0]) > TEAM_MAX_AGE:
        return status
    mine = status if status.get("gw") == gw else {}
    warnings = list(mine.get("warnings", []))
    if mine.get("state") not in (None, "done"):
        warnings.append(f"The deadline run is {mine['state']}; this team is from an earlier run.")
    return {**mine, "gw": gw, "state": "done", "finished_at": made[0], "push": state["push"],
            "team_md": state["team_md"], "warnings": warnings}


def main(argv: list[str]) -> dict:
    status_url = argv[0]
    now = (datetime.fromisoformat(argv[argv.index("--at") + 1].replace("Z", "+00:00"))
           if "--at" in argv else datetime.now(timezone.utc))
    try:
        status = fetch(status_url)
    except Exception as e:  # noqa: BLE001 - a missing status is itself the news
        status = {"state": "unreadable", "error": str(e)[:200]}
    try:
        state = fetch(status_url.rsplit("/", 1)[0] + "/state.json")
    except Exception:  # noqa: BLE001 - the deadline task's own status still stands
        state = {}
    try:
        events = [(e["id"], e["deadline_time"])
                  for e in fetch("https://fantasy.premierleague.com/api/bootstrap-static/")["events"]]
        source = "fpl"
    except Exception:  # noqa: BLE001 - FPL blocked or down: use the PC's last copy
        events = [(e["gw"], e["deadline"])
                  for e in state.get("upcoming") or status.get("upcoming", [])]
        source = "pc_snapshot"
    upcoming = [(gw, datetime.fromisoformat(d.replace("Z", "+00:00"))) for gw, d in events]
    upcoming = [(gw, d) for gw, d in upcoming if d > now]
    if not upcoming:
        return {"role": "none", "reason": "no upcoming deadline known", "deadline_source": source}
    gw, deadline = upcoming[0]
    role, when = roles(deadline, now)
    status = with_team(status, state, gw, now)
    fresh = status.get("gw") == gw
    return {
        "role": "+".join(role) or "none",
        "gw": gw,
        "deadline_uk": deadline.astimezone(LONDON).strftime("%a %d %b %H:%M"),
        "hours_left": round((deadline - now).total_seconds() / 3600, 1),
        "deadline_source": source,
        **when,
        "pc_fresh": fresh,
        "pc_state": status.get("state") if fresh else ("stale" if "gw" in status else status.get("state", "none")),
        "pc": status if fresh else {k: status.get(k) for k in ("gw", "state", "finished_at", "error")},
    }


def _selfcheck() -> None:
    sat11 = datetime(2026, 12, 5, 11, 0, tzinfo=timezone.utc)   # GW14
    tue18 = datetime(2026, 12, 29, 18, 0, tzinfo=timezone.utc)  # GW18
    sat1330 = datetime(2026, 12, 12, 13, 30, tzinfo=timezone.utc)  # GW15
    at = lambda s: datetime.fromisoformat(s).replace(tzinfo=timezone.utc)  # noqa: E731
    assert roles(sat11, at("2026-12-04T21:09"))[0] == ["check"]
    assert roles(sat11, at("2026-12-05T07:10"))[0] == ["last"]
    assert roles(sat11, at("2026-12-04T15:07"))[0] == []
    assert roles(tue18, at("2026-12-29T11:15"))[0] == ["check"]
    assert roles(tue18, at("2026-12-29T15:07"))[0] == ["last"]
    assert roles(sat1330, at("2026-12-11T21:07"))[0] == ["check"]
    assert roles(sat1330, at("2026-12-12T11:07"))[0] == ["last"]
    bst = datetime(2027, 4, 10, 10, 0, tzinfo=timezone.utc)  # Sat 11:00 BST
    assert pc_run(bst).astimezone(LONDON).hour == 18
    assert roles(bst, at("2027-04-09T21:07"))[0] == ["check"]  # PC 17:00 UTC + 3h
    assert roles(bst, at("2027-04-10T07:07"))[0] == ["last"]
    # A team from any run counts, unless it is old or for another week.
    now = at("2026-12-29T11:15")
    state = {"gw": 18, "push": "p", "team_md": "t",
             "variants": [{"generated_at": "2026-12-29T07:13:00+00:00"}]}
    failed = {"gw": 18, "state": "failed", "error": "x"}
    got = with_team(failed, state, 18, now)
    assert (got["state"], got["push"], len(got["warnings"])) == ("done", "p", 1)
    assert with_team({"state": "unreadable"}, state, 18, now)["state"] == "done"
    assert with_team(failed, state, 19, now) is failed
    assert with_team(failed, {}, 18, now) is failed
    state["variants"][0]["generated_at"] = "2026-12-28T07:13:00+00:00"
    assert with_team(failed, state, 18, now) is failed
    print("selfcheck ok")


if __name__ == "__main__":
    if sys.argv[1:] == ["--selfcheck"]:
        _selfcheck()
    else:
        print(json.dumps(main(sys.argv[1:]), ensure_ascii=False, indent=1))
