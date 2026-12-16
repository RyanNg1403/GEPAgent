"""Live 3-tab dashboard for the Section 5.4.5 ablation (GEPAgent self-selecting vs round-robin).

    uv run --project GEPAgent python GEPAgent/scripts/ablation_545_dashboard.py \
        --sandbox shell/gepagent-rr --live-name agentic-round-robin-clean
    uv run --project GEPAgent python GEPAgent/scripts/ablation_545_dashboard.py \
        --sandboxes tutorbench=shell/tb-rr,ifbench=shell/if-rr,hover=shell/hv-rr
    uv run --project GEPAgent python GEPAgent/scripts/ablation_545_dashboard.py --local

Loads the finished official GEPAgent (``agentic``) curves and D_test reference locally once from
``GEPAgent/results/`` (and ``runs-archive/``), polling only the live round-robin run per benchmark.
"""

from __future__ import annotations

import argparse
import contextlib
import datetime
import hashlib
import json
import pathlib
import subprocess
import tarfile
import threading
import time
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

REMOTE_ROOT = "/home/agent/work/GEPAgent"
REMOTE_LOGS = "/home/agent/work"
ICT = datetime.timedelta(hours=7)

HERE = pathlib.Path(__file__).resolve().parent
REPO_ROOT = HERE.parent
HTML_PAGE = (HERE / "ablation_545_dashboard.html").read_text(encoding="utf-8")

BENCHMARKS: dict[str, dict[str, Any]] = {
    "tutorbench": {
        "title": "TutorBench",
        "rollout_kind": "tutorbench-tutor",
        "budget": 5_000,
        "rejected_rollouts": 80,
    },
    "ifbench": {
        "title": "IFBench",
        "rollout_kind": "ifbench-stage1",
        "budget": 3_600,
        "rejected_rollouts": 80,
    },
    "hover": {
        "title": "HoVer",
        "rollout_kind": "hover-summarize1",
        "budget": 7_000,
        "rejected_rollouts": 120,
    },
}

# Small self-contained collector piped to python3 (local or inside sbx cloud sandbox).
LIVE_COLLECTOR = r"""
import contextlib, datetime, hashlib, json, pathlib, statistics, subprocess, sys

bench = sys.argv[1]
runs_dir = pathlib.Path(sys.argv[2])
logs_dir = pathlib.Path(sys.argv[3]) if sys.argv[3] else None
name = sys.argv[4]
rollout_kind = sys.argv[5]
default_budget = int(sys.argv[6])
rejected_fallback = int(sys.argv[7])

ICT = datetime.timedelta(hours=7)
NOW = datetime.datetime.now(datetime.UTC)

def read_json(p):
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None

def read_jsonl(p):
    if not p.exists():
        return []
    out = []
    for line in p.read_text(errors="replace").splitlines():
        with contextlib.suppress(ValueError):
            out.append(json.loads(line))
    return out

def spend_curve(rows, step=25):
    points, total, rollouts, emit = [], 0.0, 0, 0
    for row in rows:
        total += float(row.get("usd") or 0)
        if row.get("kind") == rollout_kind:
            rollouts += 1
            if rollouts >= emit:
                points.append({"r": rollouts, "tot": round(total, 4)})
                emit = rollouts + step
    if rollouts > 0 or total > 0:
        points.append({"r": rollouts, "tot": round(total, 4)})
    return points, total, rollouts

def processes():
    try:
        out = subprocess.check_output(["ps", "-eo", "args"], text=True)
    except (OSError, subprocess.CalledProcessError):
        return []
    return [l.strip() for l in out.splitlines() if "gepagent" in l and "dashboard" not in l]

def status_of(state, running):
    for line in running:
        toks = line.split()
        if "test" in toks and bench in toks and name in toks:
            return "scoring_dtest"
        if "run" in toks and bench in toks and "--name" in toks:
            idx = toks.index("--name")
            if idx + 1 < len(toks) and toks[idx + 1] == name:
                return "running"
    if state.get("final"):
        return "finished"
    return "stopped" if state else "waiting"

def active_step(folder, done_ids):
    traces = sorted((folder / "mutations").glob("m*.jsonl"), key=lambda p: int(p.stem[1:] or 0))
    if not traces or traces[-1].stem in done_ids:
        return None
    phase = "reflecting"
    for ev in read_jsonl(traces[-1]):
        kind, tname = ev.get("type"), ev.get("name")
        if kind == "tool" and tname == "submit":
            phase = "scoring child"
        elif kind == "verdict":
            phase = "updating memory"
    return {"id": traces[-1].stem, "phase": phase}

def ict(minutes):
    return (NOW + ICT + datetime.timedelta(minutes=minutes)).strftime("%H:%M")

folder = runs_dir / name
state = read_json(folder / "state.json") or {}
settings = state.get("settings") or {}
spend_rows = read_jsonl(folder / "spend.jsonl")
curve, total_usd, spend_rollouts = spend_curve(spend_rows)

pool = {k: v for k, v in (state.get("pool") or {}).items() if isinstance(v, dict)}
seed = pool.get("c0") or {}
start_r = int(seed.get("pareto_samples") or 0)
best_id = max(pool, key=lambda k: pool[k].get("pareto_mean", 0)) if pool else None

mutations = read_jsonl(folder / "mutations.jsonl")
pareto = (
    [{"r": start_r, "best": round(seed["pareto_mean"], 4), "id": "c0"}]
    if "pareto_mean" in seed
    else []
)
at = start_r
rejected_rollouts = []
done_ids = set()
for m in mutations:
    mid = m.get("id", "")
    done_ids.add(mid)
    mr = int(m.get("rollouts") or 0)
    at += mr
    if not m.get("accepted") and mr > 0:
        rejected_rollouts.append(mr)
    if m.get("best_pareto_mean") is not None:
        pareto.append({"r": at, "best": round(float(m["best_pareto_mean"]), 4), "id": mid})

running = processes()
status = status_of(state, running)
state_rollouts = int(state.get("rollouts") or 0)
# Task-call counts include retries. The saved state is authoritative after search.
live_rollouts = state_rollouts if state.get("final") else max(state_rollouts, spend_rollouts)
budget = int(settings.get("rollout_budget") or default_budget)
usd_cap = float(settings.get("usd_budget") or 0)
stall = int(state.get("stall") or 0)
stall_limit = int(settings.get("stall_limit") or 10)

elapsed_min = None
eta = None
if spend_rows:
    t0 = datetime.datetime.fromisoformat(spend_rows[0]["at"])
    t1 = NOW if status == "running" else datetime.datetime.fromisoformat(spend_rows[-1]["at"])
    elapsed = max(0.1, (t1 - t0).total_seconds() / 60)
    elapsed_min = round(elapsed, 1)
    if status == "running" and live_rollouts > 0:
        rate = live_rollouts / elapsed
        stop_at = budget
        if usd_cap and total_usd > 0:
            stop_at = min(stop_at, int(live_rollouts * usd_cap / total_usd))
        med = statistics.median(rejected_rollouts) if rejected_rollouts else rejected_fallback
        early = min(stop_at, max(live_rollouts, state_rollouts + max(0, stall_limit - stall) * med))
        eta = {
            "early": ict((early - live_rollouts) / rate),
            "late": ict((stop_at - live_rollouts) / rate),
        }

# Check optional D_test result written in run folder (test.json or test-result.json)
dtest = None
for fname in ("test.json", "test-result.json"):
    t = read_json(folder / fname)
    if isinstance(t, dict):
        dtest = t
        break

log_tail = ""
if logs_dir:
    candidates = (
        logs_dir / f"{bench}-{name}.log",
        logs_dir / f"{name}.log",
        logs_dir / f"{bench}.log",
    )
    for p in candidates:
        if p.exists():
            log_tail = "\n".join(p.read_text(errors="replace").splitlines()[-35:])
            break

print(json.dumps({
    "name": name,
    "exists": folder.exists(),
    "status": status,
    "rollouts": live_rollouts,
    "budget": budget,
    "mutations_done": int(state.get("mutations") or len(mutations)),
    "accepted": int(state.get("accepted") or sum(1 for m in mutations if m.get("accepted"))),
    "stall": stall,
    "stall_limit": stall_limit,
    "c0_pareto": seed.get("pareto_mean"),
    "best_pareto": pool[best_id]["pareto_mean"] if best_id else None,
    "best_id": best_id,
    "spend_tot": round(total_usd, 4),
    "spend_curve": curve,
    "pareto_curve": pareto,
    "active": active_step(folder, done_ids),
    "elapsed_min": elapsed_min,
    "eta": eta,
    "dtest": dtest,
    "search_digest": hashlib.sha256((folder / "mutations.jsonl").read_bytes()).hexdigest()
        if mutations and state.get("final") else None,
    "log_tail": log_tail,
}))
"""


def _read_json(path: pathlib.Path) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except OSError, ValueError:
        return None


def _read_jsonl(path: pathlib.Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    out: list[dict[str, Any]] = []
    for line in path.read_text(errors="replace").splitlines():
        with contextlib.suppress(ValueError):
            out.append(json.loads(line))
    return out


def _archive_spend_curve(bench: str, rollout_kind: str, step: int = 25) -> list[dict[str, Any]]:
    archive = REPO_ROOT / "results" / "runs-archive" / f"{bench}-runs.tar.xz"
    if not archive.exists():
        return []
    try:
        with tarfile.open(archive, "r:xz") as tf:
            member = next(
                (
                    m
                    for m in tf.getmembers()
                    if m.name.endswith("/agentic/spend.jsonl")
                    and not m.name.rsplit("/", 1)[-1].startswith("._")
                ),
                None,
            )
            if member is None:
                return []
            extracted = tf.extractfile(member)
            if extracted is None:
                return []
            rows = [
                json.loads(line) for line in extracted.read().decode().splitlines() if line.strip()
            ]
    except Exception:
        return []
    points, total, rollouts, emit = [], 0.0, 0, 0
    for row in rows:
        total += float(row.get("usd") or 0)
        if row.get("kind") == rollout_kind:
            rollouts += 1
            if rollouts >= emit:
                points.append({"r": rollouts, "tot": round(total, 4)})
                emit = rollouts + step
    if rollouts > 0 or total > 0:
        points.append({"r": rollouts, "tot": round(total, 4)})
    return points


def load_reference(bench: str) -> dict[str, Any]:
    """Load the finished official GEPAgent (``agentic``) reference data once from ``results/``."""
    cfg = BENCHMARKS[bench]
    res_dir = REPO_ROOT / "results" / bench
    folder = res_dir / "agentic"
    state = _read_json(folder / "state.json") or {}
    settings = state.get("settings") or {}
    spend_summary = _read_json(folder / "spend.json") or {}
    total_usd = float((spend_summary.get("all") or {}).get("usd") or 0)
    pool = {k: v for k, v in (state.get("pool") or {}).items() if isinstance(v, dict)}
    seed = pool.get("c0") or {}
    start_r = int(seed.get("pareto_samples") or 0)
    best_id = max(pool, key=lambda k: pool[k].get("pareto_mean", 0)) if pool else None

    mutations = _read_jsonl(folder / "mutations.jsonl")
    pareto = (
        [{"r": start_r, "best": round(seed["pareto_mean"], 4), "id": "c0"}]
        if "pareto_mean" in seed
        else []
    )
    at = start_r
    for m in mutations:
        at += int(m.get("rollouts") or 0)
        if m.get("best_pareto_mean") is not None:
            pareto.append(
                {"r": at, "best": round(float(m["best_pareto_mean"]), 4), "id": m.get("id", "")}
            )

    test_json = _read_json(res_dir / "test.json") or {}
    spend_curve = _archive_spend_curve(bench, cfg["rollout_kind"])

    return {
        "name": "agentic",
        "status": "finished",
        "rollouts": int(state.get("rollouts") or 0),
        "budget": int(settings.get("rollout_budget") or cfg["budget"]),
        "mutations_done": int(state.get("mutations") or len(mutations)),
        "accepted": int(state.get("accepted") or sum(1 for m in mutations if m.get("accepted"))),
        "stall": int(state.get("stall") or 0),
        "stall_limit": int(settings.get("stall_limit") or 10),
        "c0_pareto": seed.get("pareto_mean"),
        "best_pareto": pool[best_id]["pareto_mean"] if best_id else None,
        "best_id": best_id,
        "spend_tot": round(total_usd, 4),
        "spend_curve": spend_curve,
        "pareto_curve": pareto,
        "dtest": {
            "c0_mean": (test_json.get("c0") or {}).get("mean"),
            "mean": (test_json.get("agentic") or {}).get("mean"),
            "gain": (test_json.get("agentic") or {}).get("gain"),
            "gain_95": (test_json.get("agentic") or {}).get("gain_95"),
        },
    }


class MultiBenchPoller:
    def __init__(
        self,
        *,
        local: bool,
        sandboxes: dict[str, str],
        live_name: str,
        interval: float,
    ) -> None:
        self.local = local
        self.sandboxes = sandboxes
        self.live_name = live_name
        self.interval = interval
        self.references = {b: load_reference(b) for b in BENCHMARKS}
        self._lock = threading.Lock()
        self._latest: dict[str, Any] | None = None

    def _published_comparison(
        self, bench: str, live: dict[str, Any] | None
    ) -> dict[str, Any] | None:
        """Only show the archived interval for the corresponding finished search and test."""
        if not live or not live.get("search_digest") or not live.get("dtest"):
            return None
        folder = REPO_ROOT / "results" / bench
        log = folder / "agentic-round-robin" / "mutations.jsonl"
        if (
            not log.is_file()
            or hashlib.sha256(log.read_bytes()).hexdigest() != live["search_digest"]
        ):
            return None
        published = _read_json(folder / "test.json") or {}
        rr = published.get("agentic_round_robin") or {}
        current = live["dtest"].get(self.live_name) or {}
        if not rr or any(current.get(k) != rr[k] for k in ("mean", "scored")):
            return None
        return {"rr": rr, "paired": published.get("paired", {}).get("agentic_minus_round_robin")}

    def _poll_one(self, bench: str) -> dict[str, Any]:
        cfg = BENCHMARKS[bench]
        if self.local:
            cmd = [
                "python3",
                "-",
                bench,
                str(REPO_ROOT / "runs" / bench),
                "",
                self.live_name,
                cfg["rollout_kind"],
                str(cfg["budget"]),
                str(cfg["rejected_rollouts"]),
            ]
        else:
            sbx = self.sandboxes[bench]
            cmd = [
                "sbx",
                "--cloud",
                "--no-input",
                "exec",
                sbx,
                "--",
                "python3",
                "-",
                bench,
                f"{REMOTE_ROOT}/runs/{bench}",
                REMOTE_LOGS,
                self.live_name,
                cfg["rollout_kind"],
                str(cfg["budget"]),
                str(cfg["rejected_rollouts"]),
            ]
        try:
            proc = subprocess.run(
                cmd,
                input=LIVE_COLLECTOR,
                capture_output=True,
                text=True,
                timeout=40,
                check=False,
            )
            if proc.returncode != 0:
                raise RuntimeError((proc.stderr or proc.stdout or f"exit {proc.returncode}")[-400:])
            return {"live": json.loads(proc.stdout), "error": None}
        except Exception as exc:
            return {"live": None, "error": str(exc).strip()}

    def poll_once(self) -> dict[str, Any]:
        results: dict[str, dict[str, Any]] = {}
        threads = []

        def worker(b: str) -> None:
            results[b] = self._poll_one(b)

        for b in BENCHMARKS:
            t = threading.Thread(target=worker, args=(b,))
            t.start()
            threads.append(t)
        for t in threads:
            t.join()

        now_ict = (datetime.datetime.now(datetime.UTC) + ICT).strftime("%H:%M:%S")
        with self._lock:
            prev_benches = (self._latest or {}).get("benchmarks") or {}
            benches_out: dict[str, Any] = {}
            for b, cfg in BENCHMARKS.items():
                res = results[b]
                live = res["live"] or (prev_benches.get(b) or {}).get("live")
                benches_out[b] = {
                    "key": b,
                    "title": cfg["title"],
                    "sandbox": "local" if self.local else self.sandboxes[b],
                    "official": self.references[b],
                    "live": live,
                    "comparison": self._published_comparison(b, live),
                    "error": res["error"],
                }
            payload = {
                "fetched_at_ict": now_ict,
                "live_name": self.live_name,
                "order": list(BENCHMARKS),
                "benchmarks": benches_out,
            }
            self._latest = payload
            return payload

    def cached(self) -> dict[str, Any]:
        with self._lock:
            if self._latest is not None:
                return self._latest
        return self.poll_once()

    def start(self) -> None:
        def loop() -> None:
            while True:
                time.sleep(self.interval)
                self.poll_once()

        threading.Thread(target=loop, daemon=True).start()


def make_handler(poller: MultiBenchPoller) -> type[BaseHTTPRequestHandler]:
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            return

        def _send(self, body: bytes, content_type: str) -> None:
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", content_type)
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:
            if self.path == "/" or self.path.startswith("/?"):
                self._send(HTML_PAGE.encode("utf-8"), "text/html; charset=utf-8")
            elif self.path.startswith("/api/status"):
                data = poller.poll_once() if "force=1" in self.path else poller.cached()
                self._send(json.dumps(data).encode("utf-8"), "application/json; charset=utf-8")
            else:
                self.send_error(HTTPStatus.NOT_FOUND)

    return Handler


def _parse_sandboxes(default_sandbox: str, raw: str | None) -> dict[str, str]:
    mapping = dict.fromkeys(BENCHMARKS, default_sandbox)
    if not raw:
        return mapping
    for item in raw.split(","):
        k, sep, v = item.partition("=")
        if not sep or k.strip() not in BENCHMARKS:
            raise SystemExit(f"Invalid --sandboxes entry {item!r}; use bench=sandbox_name")
        mapping[k.strip()] = v.strip()
    return mapping


def main() -> None:
    parser = argparse.ArgumentParser(description="Live 3-tab dashboard for Section 5.4.5 ablation.")
    parser.add_argument("--sandbox", default="shell/gepagent-rr", help="Single shared sbx sandbox")
    parser.add_argument(
        "--sandboxes",
        help="Optional per-benchmark mapping: tutorbench=sbx1,ifbench=sbx2,hover=sbx3",
    )
    parser.add_argument(
        "--local", action="store_true", help="Read live runs from local GEPAgent/runs/"
    )
    parser.add_argument(
        "--live-name",
        default="agentic-round-robin-clean",
        help="Run name of the new round-robin runs (default: agentic-round-robin-clean)",
    )
    parser.add_argument("--port", type=int, default=8766)
    parser.add_argument("--interval", type=float, default=15.0)
    args = parser.parse_args()

    sandboxes = _parse_sandboxes(args.sandbox, args.sandboxes)
    poller = MultiBenchPoller(
        local=args.local,
        sandboxes=sandboxes,
        live_name=args.live_name,
        interval=args.interval,
    )
    poller.poll_once()
    poller.start()
    server = ThreadingHTTPServer(("127.0.0.1", args.port), make_handler(poller))
    src = "local" if args.local else ", ".join(f"{k}={v}" for k, v in sandboxes.items())
    print(f"5.4.5 ablation dashboard at http://127.0.0.1:{args.port} ({src})", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
