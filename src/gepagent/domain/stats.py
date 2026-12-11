"""Student's t critical values, from the regularized incomplete beta function.

No SciPy: the continued fraction of Numerical Recipes (``betacf``) is enough for the one-sided
critical values the acceptance test needs.
"""

from __future__ import annotations

import math

_EPS = 3e-12
_FPMIN = 1e-30
_MAX_TERMS = 200
_BISECTIONS = 80


def _clamp(value: float) -> float:
    return _FPMIN if abs(value) < _FPMIN else value


def _betacf(a: float, b: float, x: float) -> float:
    qab, qap, qam = a + b, a + 1.0, a - 1.0
    c = 1.0
    d = 1.0 / _clamp(1.0 - qab * x / qap)
    h = d
    for m in range(1, _MAX_TERMS + 1):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 / _clamp(1.0 + aa * d)
        c = _clamp(1.0 + aa / c)
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 / _clamp(1.0 + aa * d)
        c = _clamp(1.0 + aa / c)
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < _EPS:
            break
    return h


def regularized_incomplete_beta(a: float, b: float, x: float) -> float:
    """I_x(a, b)."""

    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    front = math.exp(
        math.lgamma(a + b)
        - math.lgamma(a)
        - math.lgamma(b)
        + a * math.log(x)
        + b * math.log(1.0 - x)
    )
    if x < (a + 1.0) / (a + b + 2.0):
        return front * _betacf(a, b, x) / a
    return 1.0 - front * _betacf(b, a, 1.0 - x) / b


def upper_tail(t: float, df: int) -> float:
    """P(T > t) for t >= 0 under Student's t with ``df`` degrees of freedom."""

    return 0.5 * regularized_incomplete_beta(0.5 * df, 0.5, df / (df + t * t))


def t_critical(df: int, alpha: float) -> float:
    """The one-sided upper critical value t_{1 - alpha, df}."""

    if df < 1:
        raise ValueError(f"df must be >= 1, got {df}")
    if not 0.0 < alpha < 0.5:
        raise ValueError(f"alpha must be in (0, 0.5), got {alpha}")
    lo, hi = 0.0, 1.0
    while upper_tail(hi, df) > alpha:
        hi *= 2.0
    for _ in range(_BISECTIONS):
        mid = 0.5 * (lo + hi)
        if upper_tail(mid, df) > alpha:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)
