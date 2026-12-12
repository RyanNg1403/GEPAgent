"""The verdict the reflection agent reads after its child was judged."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

from gepagent.application.ports import Instance, ReflectionProfile, Rollout
from gepagent.domain.acceptance import AcceptanceCheck, AcceptanceRule
from gepagent.domain.candidate import Mutation
from gepagent.domain.settings import Settings

_EPS = 1e-9


def verdict_text[I: Instance](
    *,
    mutation: Mutation,
    judged: Sequence[I],
    instances: Mapping[str, I],
    parent: Mapping[str, Rollout],
    child: Mapping[str, Rollout],
    rule: AcceptanceRule,
    check: AcceptanceCheck,
    profile: ReflectionProfile[I],
    settings: Settings,
) -> str:
    delta = mutation.delta
    change = "unknown" if delta is None else f"{delta:+.3f}"
    where = (
        profile.acceptance_where(len(mutation.acceptance))
        if mutation.acceptance
        else ("the minibatch")
    )
    gate = rule.describe(check)
    head = (
        f"Accepted: on {where}, the child's mean changed by {change}, above the {gate}."
        if mutation.accepted
        else f"Rejected: on {where}, the child's mean changed by {change}, not above the {gate}."
    )
    shared = [i.id for i in judged if i.id in parent and i.id in child]
    up = sum(1 for k in shared if _score(child[k]) > _score(parent[k]) + _EPS)
    down = sum(1 for k in shared if _score(child[k]) < _score(parent[k]) - _EPS)
    metrics = profile.metric_summary(shared, instances, parent, child)
    return (
        f"{head}\n\nOn those {len(shared)} samples the child scored higher on {up} and "
        f"lower on {down}.{' ' + metrics if metrics else ''}\n\n{profile.verdict_tail(settings)}"
    )


def _score(rollout: Rollout) -> float:
    assert rollout.score is not None
    return rollout.score
