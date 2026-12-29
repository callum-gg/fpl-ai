"""Basic FPL pick from FPL's public API alone: the cloud fallback for when the PC's model can't run.

Next-GW points are FPL's own ep_next; the two GWs after are that rate scaled by fixture
difficulty. Free transfers only, greedy. Stdlib only: the cloud sandbox has no requests/numpy.

    python3 scripts/basic_pick.py [entry_id] [--ft N] [--publish] [--request]

--publish  put the pick in the shared gist, where the widget and web app show it as "Basic"
--request  ask the PC to run the full model when it is next awake
Both need FPL_GIST_ID and FPL_GIST_TOKEN (gist access only) in the environment. With the id,
the pick also starts from the squad the PC last synced, which FPL's public API does not show
before a deadline.

The last line starts "PUSH:" and is a one-line summary for a phone notification.
"""

from __future__ import annotations

import json
import os
import sys
import urllib.request
from collections import Counter
from datetime import datetime, timezone

API = "https://fantasy.premierleague.com/api/"
POS = {1: "GK", 2: "DEF", 3: "MID", 4: "FWD"}
# ponytail: crude difficulty multipliers and a 1-point transfer bar; the PC's model is the
# real forecast, this only has to be sane when the PC is off.
FDR = {1: 1.25, 2: 1.1, 3: 1.0, 4: 0.85, 5: 0.7}
HORIZON = 3
MIN_GAIN = 1.0
MAX_FT = 5  # mirrors api/src/fplai/rules.py free_transfers_next


def get(path: str):
    req = urllib.request.Request(API + path, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=30) as r:
        return json.load(r)


def gist(files: dict | None = None) -> dict:
    """Read the shared gist's files, or write these: {name: object}."""
    headers = {"User-Agent": "fpl-ai", "Accept": "application/vnd.github+json"}
    if token := os.environ.get("FPL_GIST_TOKEN"):
        headers["Authorization"] = f"Bearer {token}"
    body = None if files is None else json.dumps(
        {"files": {n: {"content": json.dumps(d, ensure_ascii=False)} for n, d in files.items()}}
    ).encode()
    req = urllib.request.Request("https://api.github.com/gists/" + os.environ["FPL_GIST_ID"],
                                 data=body, headers=headers, method="PATCH" if files else "GET")
    with urllib.request.urlopen(req, timeout=30) as r:
        return json.load(r)["files"]


def synced_squad(next_gw: int) -> dict | None:
    """The squad as the PC last read it from FPL, if it is for the coming gameweek."""
    if not os.environ.get("FPL_GIST_ID"):
        return None
    try:
        squad = json.loads(gist()["state.json"]["content"])["squad"]
    except Exception as e:  # noqa: BLE001 - the public API still gives a usable squad
        print(f"(shared squad unavailable, using FPL's public one: {e})", file=sys.stderr)
        return None
    ok = squad and squad["gw"] == next_gw and len([p for p in squad["picks"] if p["id"]]) == 15
    return squad if ok else None


def free_transfers(history: dict, next_gw: int) -> int:
    """GW2 starts on 1 FT. A Wildcard/Free Hit week keeps the bank and accrues nothing."""
    chips = {c["event"]: c["name"] for c in history["chips"]}
    ft = 1
    for h in history["current"]:
        gw = h["event"]
        if gw < 2 or gw >= next_gw:
            continue
        if chips.get(gw) not in ("wildcard", "freehit"):
            ft = min(MAX_FT, max(0, ft - h["event_transfers"]) + 1)
    return ft


def uk(iso: str) -> str:
    dt = datetime.fromisoformat(iso.replace("Z", "+00:00"))
    try:
        from zoneinfo import ZoneInfo

        dt = dt.astimezone(ZoneInfo("Europe/London"))
    except Exception:  # noqa: BLE001 - no tz database: show UTC
        pass
    return dt.strftime("%a %d %b %H:%M %Z")


def main(argv: list[str]) -> None:
    argv = list(argv)
    ft_override = None
    if "--ft" in argv:
        i = argv.index("--ft")
        ft_override = int(argv[i + 1])
        del argv[i:i + 2]
    args = [a for a in argv if not a.startswith("--")]
    entry = int(args[0]) if args else 6756292
    if "--request" in argv:     # first, so a pick that fails still leaves the request behind
        gist({"request.json": {"requested_at": datetime.now(timezone.utc).isoformat(timespec="seconds")}})
        print("Full run requested: the PC starts it within about 5 minutes of being awake.\n")

    boot = get("bootstrap-static/")
    now = datetime.now(timezone.utc)
    events = boot["events"]
    nxt = next(e for e in events
               if datetime.fromisoformat(e["deadline_time"].replace("Z", "+00:00")) > now)
    next_gw = nxt["id"]
    cur_gw = next_gw - 1
    els = {e["id"]: e for e in boot["elements"]}
    teams = {t["id"]: t["short_name"] for t in boot["teams"]}

    history = get(f"entry/{entry}/history/")
    picks = get(f"entry/{entry}/event/{cur_gw}/picks/")
    transfers = get(f"entry/{entry}/transfers/")
    squad = [p["element"] for p in picks["picks"]]
    bank = picks["entry_history"]["bank"]
    if picks.get("active_chip") == "freehit":
        # The Free Hit squad reverts; the real squad is the one before it.
        squad = [p["element"] for p in get(f"entry/{entry}/event/{cur_gw - 1}/picks/")["picks"]]
    # Transfers already made for the coming deadline show here once confirmed.
    pending = [t for t in transfers if t["event"] == next_gw]
    synced = synced_squad(next_gw)
    if synced:
        squad, bank = [p["id"] for p in synced["picks"]], synced["bank"]
        since = datetime.fromisoformat(synced["synced_at"])
        pending = [t for t in pending
                   if datetime.fromisoformat(t["time"].replace("Z", "+00:00")) > since]
    for t in pending:
        squad = [t["element_in"] if p == t["element_out"] else p for p in squad]
        bank += t["element_out_cost"] - t["element_in_cost"]
    ft = (ft_override if ft_override is not None
          else synced["free_transfers"] if synced else free_transfers(history, next_gw))
    ft = max(0, ft - len(pending))

    # Selling price: purchase + half the rise, rounded down. Purchase is the latest transfer in,
    # else the GW1 price.
    bought = {}
    for t in sorted(transfers, key=lambda t: t["time"]):
        bought[t["element_in"]] = t["element_in_cost"]

    def purchase(pid: int) -> int:
        if pid in bought:
            return bought[pid]
        hist = get(f"element-summary/{pid}/")["history"]
        return hist[0]["value"] if hist else els[pid]["now_cost"]

    def selling(pid: int) -> int:
        now_c, buy = els[pid]["now_cost"], purchase(pid)
        return now_c if now_c <= buy else buy + (now_c - buy) // 2

    known = {p["id"]: p["sell"] for p in synced["picks"]} if synced else {}
    sell = {pid: known.get(pid) or selling(pid) for pid in squad}

    fx: dict[int, dict[int, list[int]]] = {}
    for f in get("fixtures/"):
        if f["event"] and next_gw <= f["event"] < next_gw + HORIZON:
            fx.setdefault(f["team_h"], {}).setdefault(f["event"], []).append(f["team_h_difficulty"])
            fx.setdefault(f["team_a"], {}).setdefault(f["event"], []).append(f["team_a_difficulty"])

    def ep(pid: int) -> float:
        return float(els[pid]["ep_next"] or 0)

    def horizon(pid: int) -> float:
        e = els[pid]
        team_fx = fx.get(e["team"], {})
        first = sum(FDR[d] for d in team_fx.get(next_gw, []))
        chance = e["chance_of_playing_next_round"]
        avail = 1.0 if chance is None else chance / 100
        rate = ep(pid) / (first * avail) if first and avail else 0.0
        later = sum(FDR[d] for g in range(next_gw + 1, next_gw + HORIZON)
                    for d in team_fx.get(g, []))
        return ep(pid) + rate * later

    def best_swap(sq: list[int], bk: int):
        clubs = Counter(els[p]["team"] for p in sq)
        best = None
        for out in sq:
            budget = bk + sell.get(out, els[out]["now_cost"])
            for pid, e in els.items():
                if (pid in sq or e["element_type"] != els[out]["element_type"]
                        or e["status"] in ("u", "n") or e["now_cost"] > budget):
                    continue
                if e["team"] != els[out]["team"] and clubs[e["team"]] >= 3:
                    continue
                gain = horizon(pid) - horizon(out)
                if best is None or gain > best[0]:
                    best = (gain, out, pid)
        return best

    moves, bk = [], bank
    for _ in range(min(ft, 2)):
        swap = best_swap(squad, bk)
        if not swap or swap[0] < MIN_GAIN:
            break
        gain, out, pid = swap
        bk += sell.get(out, els[out]["now_cost"]) - els[pid]["now_cost"]
        sell[pid] = els[pid]["now_cost"]
        squad = [pid if p == out else p for p in squad]
        moves.append((out, pid, gain))
    extra = best_swap(squad, bk)  # what a -4 would buy, for the owner to judge

    by = {t: sorted((p for p in squad if els[p]["element_type"] == t), key=ep, reverse=True)
          for t in POS}
    xi, formation, top = [], "", -1.0
    for d in range(3, 6):
        for m in range(2, 6):
            f = 10 - d - m
            if 1 <= f <= 3 and len(by[2]) >= d and len(by[3]) >= m and len(by[4]) >= f:
                cand = by[1][:1] + by[2][:d] + by[3][:m] + by[4][:f]
                total = sum(ep(p) for p in cand)
                if total > top:
                    xi, formation, top = cand, f"{d}-{m}-{f}", total
    bench = by[1][1:] + sorted((p for p in squad if p not in xi and els[p]["element_type"] != 1),
                               key=ep, reverse=True)
    cap, vice = sorted(xi, key=ep, reverse=True)[:2]

    def name(pid: int) -> str:
        return f"{els[pid]['web_name']} ({teams[els[pid]['team']]})"

    used = [f"{c['name']} GW{c['event']}" for c in history["chips"]]
    lines = [
        f"# GW{next_gw} basic pick (cloud fallback)",
        f"Deadline {uk(nxt['deadline_time'])}. FT {ft} (from history; override with --ft), "
        f"bank £{bank / 10:.1f}m."
        + (f" Already made for GW{next_gw}: " + ", ".join(
            f"{name(t['element_out'])} -> {name(t['element_in'])}" for t in pending) if pending else ""),
        "",
        "## Transfers",
    ]
    lines += [f"- {name(o)} -> {name(i)}  (+{g:.1f} pts over {HORIZON} GWs)" for o, i, g in moves] \
        or [f"- None: roll the transfer (no swap gains {MIN_GAIN:+.1f} over {HORIZON} GWs)"]
    if extra and extra[0] > 4:
        lines.append(f"- A -4 hit would buy {name(extra[1])} -> {name(extra[2])} "
                     f"(+{extra[0]:.1f} over {HORIZON} GWs): your call.")
    lines += [
        "",
        f"## Team ({formation}, {top:.1f} xP by FPL's ep_next)",
        f"Captain {name(cap)} ({ep(cap):.1f}), vice {name(vice)} ({ep(vice):.1f})",
    ]
    for t in POS:
        lines.append(f"- {POS[t]}: " + ", ".join(f"{name(p)} {ep(p):.1f}" for p in xi
                                                 if els[p]["element_type"] == t))
    lines.append("- Bench: " + ", ".join(f"{name(p)} {ep(p):.1f}" for p in bench))
    flags = [f"{name(p)} {els[p]['chance_of_playing_next_round']}%: {els[p]['news']}"
             for p in squad if (els[p]["chance_of_playing_next_round"] or 100) < 75]
    if flags:
        lines += ["", "## Flags"] + [f"- {f}" for f in flags]
    lines += ["", f"Chips used: {', '.join(used) or 'none'}. Chips are not evaluated here.",
              "Basic model: FPL ep_next + fixture difficulty. The PC's model is better when it can run."]
    move_txt = "; ".join(f"{els[o]['web_name']}->{els[i]['web_name']}" for o, i, _ in moves) or "roll"
    lines.append(f"PUSH: GW{next_gw} cloud pick: {move_txt}. C {els[cap]['web_name']}, "
                 f"VC {els[vice]['web_name']}. Deadline {uk(nxt['deadline_time'])}.")
    print("\n".join(lines))

    if "--publish" in argv:
        def player(pid: int) -> dict:
            return {"name": els[pid]["web_name"], "team": teams[els[pid]["team"]],
                    "pos": POS[els[pid]["element_type"]], "xp": ep(pid)}

        # The same shape as a variant in state.json (api/src/fplai/publish.py).
        gist({"basic.json": {"v": 1, "gw": next_gw, "deadline": nxt["deadline_time"], "variant": {
            "id": "basic", "label": "Basic", "source": "cloud",
            "generated_at": now.isoformat(timespec="seconds"),
            "headline": f"Basic pick from FPL's own expected points, not your model: {move_txt}.",
            "transfers": [{"out": player(o), "in": player(i), "out_price": None,
                           "in_price": els[i]["now_cost"]} for o, i, _ in moves],
            "hits": 0, "chip": None, "formation": formation, "xp": round(top, 1),
            "xp_horizon": None, "gain": None, "bank_after": bk,
            "free_transfers": ft, "captain": els[cap]["web_name"], "vice": els[vice]["web_name"],
            "xi": [player(p) for t in POS for p in xi if els[p]["element_type"] == t],
            "bench": [player(p) for p in bench], "warnings": flags}}})
        print("Published to the shared gist.", file=sys.stderr)


if __name__ == "__main__":
    for s in (sys.stdout, sys.stderr):
        getattr(s, "reconfigure", lambda **k: None)(encoding="utf-8")
    main(sys.argv[1:])
