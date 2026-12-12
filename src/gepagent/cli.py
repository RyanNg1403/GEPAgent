"""The ``gepagent`` command.

    gepagent data build tutorbench                 download and split a benchmark
    gepagent settings ifbench --variant agentic    print a preset, the exact reported settings
    gepagent run ifbench --variant agentic --name my-run [--set reflection.tool_call_budget=20]
    gepagent run ifbench --name my-run             resume: the run's saved settings win
    gepagent report ifbench my-run                 the pick, the pool and the spend
    gepagent test ifbench my-run [other-run ...]   score the seed and each pick on D_test
    gepagent repro ifbench                         data, both variants, then D_test

``--dry`` swaps the model calls for a seeded fake task and a scripted reflector.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path
from typing import Any

from gepagent.adapters import BENCHMARKS, benchmark
from gepagent.adapters.hover.data import build as build_hv
from gepagent.adapters.ifbench.data import build as build_if
from gepagent.adapters.paths import runs_directory
from gepagent.adapters.tutorbench.data import build as build_tb
from gepagent.composition import build_run, run_test
from gepagent.domain.settings import Variant
from gepagent.infrastructure.files import RunFolder, spend


def _assignments(items: list[str]) -> dict[str, str]:
    out: dict[str, str] = {}
    for item in items:
        key, sep, value = item.partition("=")
        if not sep:
            raise SystemExit(f"--set takes name=value, got {item!r}")
        out[key.strip()] = value.strip()
    return out


def _print(data: Any) -> None:
    print(json.dumps(data, indent=1, ensure_ascii=False, default=str))


def cmd_data(args: argparse.Namespace) -> None:
    adapter = benchmark(args.benchmark)
    directory: Path = adapter.data_directory
    directory.mkdir(parents=True, exist_ok=True)
    if args.benchmark == "tutorbench":
        counts = build_tb(directory, Path(args.source) if args.source else None)
    elif args.benchmark == "hover":
        counts = build_hv(directory, Path(args.source) if args.source else None)
    else:
        counts = build_if(directory, Path(args.source) if args.source else None)
    _print({"directory": str(directory), **counts})


def cmd_settings(args: argparse.Namespace) -> None:
    adapter = benchmark(args.benchmark)
    settings = adapter.preset(args.variant).with_overrides(_assignments(args.set))
    _print(settings.to_json())


async def _run(args: argparse.Namespace) -> None:
    adapter = benchmark(args.benchmark)
    directory = runs_directory(adapter.name) / args.name
    settings = adapter.preset(args.variant).with_overrides(_assignments(args.set))
    if args.dry:
        settings = settings.with_overrides({"dry": "true"})
    if RunFolder(directory).load_settings() is not None and (args.set or args.dry):
        print("Resuming: the run's saved settings are used; --set and --dry are ignored.")
    wired = build_run(adapter, settings, directory)
    try:
        result = await wired.optimizer.run()
    finally:
        if wired.gateway is not None:
            await wired.gateway.aclose()
    _print(result)


def cmd_report(args: argparse.Namespace) -> None:
    adapter = benchmark(args.benchmark)
    folder = RunFolder(runs_directory(adapter.name) / args.name)
    state = folder.load_state()
    _print(
        {
            "rollouts": state["rollouts"],
            "mutations": state["mutations"],
            "accepted": state["accepted"],
            "final": state["final"],
            "pool": state["pool"],
            "spend": spend(folder.directory / "spend.jsonl", adapter.name),
        }
    )


async def _test(args: argparse.Namespace) -> None:
    adapter = benchmark(args.benchmark)
    picks: dict[str, dict[str, str]] = {}
    dry = args.dry
    for name in args.runs:
        folder = RunFolder(runs_directory(adapter.name) / name)
        final = folder.load_state()["final"]
        if final is None:
            raise SystemExit(f"{name} has not finished")
        saved = folder.load_settings()
        dry = dry or bool(saved and saved[1].dry)
        picks[name] = folder.load_candidates()[final["picked"]].prompts
    directory = runs_directory(adapter.name) / args.runs[0]
    result = await run_test(
        adapter,
        directory,
        picks,
        workers=args.workers,
        seed=args.seed,
        dry=dry,
        limit=args.limit,
    )
    (directory / "test.json").write_text(json.dumps(result, indent=1))
    _print(result)


SPLITS = ("feedback", "pareto", "test")


async def _repro(args: argparse.Namespace) -> None:
    """Build the splits if missing, run both variants with the reported settings (runs named
    ``original`` and ``agentic``; an existing run resumes), then score both picks on D_test."""

    adapter = benchmark(args.benchmark)
    if not all((adapter.data_directory / f"{split}.jsonl").exists() for split in SPLITS):
        cmd_data(argparse.Namespace(benchmark=args.benchmark, source=args.source))
    variants = [variant.value for variant in Variant]
    for variant in variants:
        await _run(
            argparse.Namespace(
                benchmark=args.benchmark, name=variant, variant=variant, set=[], dry=args.dry
            )
        )
    await _test(
        argparse.Namespace(
            benchmark=args.benchmark,
            runs=variants,
            workers=args.workers,
            seed=args.seed,
            dry=args.dry,
            limit=None,
        )
    )


def parser() -> argparse.ArgumentParser:
    root = argparse.ArgumentParser(prog="gepagent", description=__doc__.splitlines()[0])
    commands = root.add_subparsers(dest="command", required=True)
    names = sorted(BENCHMARKS)

    data = commands.add_parser("data", help="build a benchmark's splits")
    data.add_argument("action", choices=["build"])
    data.add_argument("benchmark", choices=names)
    data.add_argument(
        "--source", help="a folder that already holds the source files, instead of downloading them"
    )
    data.set_defaults(handler=cmd_data)

    settings = commands.add_parser("settings", help="print a preset with any --set applied")
    settings.add_argument("benchmark", choices=names)
    settings.add_argument("--variant", choices=[v.value for v in Variant], default="agentic")
    settings.add_argument("--set", action="append", default=[], metavar="NAME=VALUE")
    settings.set_defaults(handler=cmd_settings)

    run = commands.add_parser("run", help="start or resume a run")
    run.add_argument("benchmark", choices=names)
    run.add_argument("--name", required=True, help="the run folder under runs/<benchmark>/")
    run.add_argument("--variant", choices=[v.value for v in Variant], default="agentic")
    run.add_argument(
        "--set",
        action="append",
        default=[],
        metavar="NAME=VALUE",
        help="override a setting: minibatch=10, reflection.tool_call_budget=20, task.model=...",
    )
    run.add_argument("--dry", action="store_true", help="no model calls")
    run.set_defaults(handler=lambda a: asyncio.run(_run(a)))

    report = commands.add_parser("report", help="a run's pick, pool and spend")
    report.add_argument("benchmark", choices=names)
    report.add_argument("name")
    report.set_defaults(handler=cmd_report)

    test = commands.add_parser("test", help="score the seed and each run's pick on D_test")
    test.add_argument("benchmark", choices=names)
    test.add_argument("runs", nargs="+")
    test.add_argument("--workers", type=int, default=12)
    test.add_argument("--seed", type=int, default=20261210, help="the bootstrap's seed")
    test.add_argument("--limit", type=int, help="the first N test instances, smoke runs only")
    test.add_argument("--dry", action="store_true")
    test.set_defaults(handler=lambda a: asyncio.run(_test(a)))

    repro = commands.add_parser(
        "repro", help="reproduce a benchmark's reported runs: data, both variants, D_test"
    )
    repro.add_argument("benchmark", choices=names)
    repro.add_argument("--source", help="as for data build")
    repro.add_argument("--workers", type=int, default=12, help="D_test workers")
    repro.add_argument("--seed", type=int, default=20261210, help="the bootstrap's seed")
    repro.add_argument("--dry", action="store_true", help="no model calls")
    repro.set_defaults(handler=lambda a: asyncio.run(_repro(a)))
    return root


def main(argv: list[str] | None = None) -> None:
    args = parser().parse_args(argv)
    try:
        args.handler(args)
    except (KeyError, ValueError, FileNotFoundError) as failure:
        print(f"gepagent: {failure}", file=sys.stderr)
        raise SystemExit(2) from failure
