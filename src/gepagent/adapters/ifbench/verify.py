"""Deterministic strict & loose verification for both IFTrain and IFBench_test samples.

Uses the official AllenAI verifiers vendored under ``_iftrain`` (from ``open_instruct/IFEvalG``)
and ``_ifbench`` (from ``allenai/IFBench/ifbench``).

The primary per-sample score matches the IFBench & GEPA papers:
``score = 0.5 * (int(prompt_strict) + int(prompt_loose))`` (values 0.0, 0.5, or 1.0).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from gepagent.adapters.ifbench._ifbench import instructions_registry as ifbench_registry
from gepagent.adapters.ifbench._iftrain import instructions_registry as iftrain_registry


@dataclass(frozen=True, slots=True)
class ConstraintResult:
    instruction_id: str
    description: str
    strict: bool
    loose: bool


@dataclass(frozen=True, slots=True)
class VerifyResult:
    score: float
    prompt_strict: bool
    prompt_loose: bool
    inst_strict: float
    inst_loose: float
    constraints: tuple[ConstraintResult, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "score": self.score,
            "prompt_strict": self.prompt_strict,
            "prompt_loose": self.prompt_loose,
            "inst_strict": self.inst_strict,
            "inst_loose": self.inst_loose,
            "constraints": [
                {
                    "id": c.instruction_id,
                    "description": c.description,
                    "strict": c.strict,
                    "loose": c.loose,
                }
                for c in self.constraints
            ],
        }


def _loose_variants(response: str) -> list[str]:
    """Exact 8 normalized variants from AllenAI IFBench ``evaluation_lib.py``."""

    lines = response.split("\n")
    no_first = "\n".join(lines[1:]).strip()
    no_last = "\n".join(lines[:-1]).strip()
    no_both = "\n".join(lines[1:-1]).strip()
    return [
        response,
        response.replace("*", ""),
        no_first,
        no_last,
        no_both,
        no_first.replace("*", ""),
        no_last.replace("*", ""),
        no_both.replace("*", ""),
    ]


def _registry(source: str) -> dict[str, Any]:
    registry: dict[str, Any]
    if source == "ifbench":
        registry = ifbench_registry.INSTRUCTION_DICT
        return registry
    if source == "iftrain":
        registry = iftrain_registry.FUNCTION_DICT
        return registry
    raise ValueError(f"Unknown IFBench sample source: {source!r}")


def supported(source: str, instruction_ids: list[str]) -> bool:
    reg = _registry(source)
    return bool(instruction_ids) and all(iid in reg for iid in instruction_ids)


def verify(
    *,
    source: str,
    prompt: str,
    instruction_id_list: list[str],
    kwargs_list: list[dict[str, Any] | None],
    response: str,
) -> VerifyResult:
    """Evaluate one response deterministically on every constraint (strict + loose)."""

    reg = _registry(source)
    variants = _loose_variants(response) if response else []
    results: list[ConstraintResult] = []

    for iid, raw_kw in zip(instruction_id_list, kwargs_list, strict=True):
        cls = reg[iid]
        inst = cls(iid)
        clean_kw = {k: v for k, v in (raw_kw or {}).items() if v is not None}
        description = inst.build_description(**clean_kw) or iid
        args = inst.get_instruction_args()
        if args and "prompt" in args:
            description = inst.build_description(prompt=prompt) or description

        strict_ok = bool(response and response.strip() and inst.check_following(response))
        if strict_ok:
            loose_ok = True
        else:
            loose_ok = any(bool(v.strip() and inst.check_following(v)) for v in variants)
        results.append(
            ConstraintResult(
                instruction_id=iid,
                description=str(description),
                strict=strict_ok,
                loose=loose_ok,
            )
        )

    n = len(results)
    prompt_strict = all(c.strict for c in results) if n else False
    prompt_loose = all(c.loose for c in results) if n else False
    inst_strict = sum(c.strict for c in results) / n if n else 0.0
    inst_loose = sum(c.loose for c in results) / n if n else 0.0
    score = 0.5 * (int(prompt_strict) + int(prompt_loose))
    return VerifyResult(
        score=score,
        prompt_strict=prompt_strict,
        prompt_loose=prompt_loose,
        inst_strict=inst_strict,
        inst_loose=inst_loose,
        constraints=tuple(results),
    )
