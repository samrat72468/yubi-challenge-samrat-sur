"""Zero-coupon curve pricing and z-spread.

A `ZeroCurve` gives a continuously compounded zero rate z(t) for any tenor t
(years): linear interpolation between pillars, flat beyond the first and last
pillar. The discount factor for a payment at time t, with an additional
parallel spread s, is

    DF(t) = exp(-(z(t) + s) * t)

Curve pricing discounts each future flow with its own zero rate instead of one
yield. Times t are ACT/365F years from settlement to the scheduled coupon date
(the curve's tenors are calendar years, independent of the bond's day count).

Z-spread: the constant s that makes the curve price equal the market price.
Because DF(t) with spread s is  exp(-z t) * exp(-s t) = exp(-z t) * (1 + r)^-t
with r = e^s - 1, the equation  sum c_j exp(-z_j t_j) (1+r)^-t_j = price  has
exactly the shape the yield solver handles, so the SAME Newton + bisection
root finder is reused and s = ln(1 + r).

Prices are per 100 face; `price_from_curve` is a CLEAN price (comparable with
a quoted price); `dirty_price_from_curve` includes accrued interest.
"""
from __future__ import annotations

import math
from bisect import bisect_right
from dataclasses import dataclass
from datetime import date
from typing import List, Optional, Sequence, Tuple

from .bond import FixedRateBond
from .pricing import FlowProfile, _check_price, build_profile, solve_periodic_rate

DAYS_IN_YEAR = 365.0
MAX_ABS_Z_SPREAD = "about -13.8 to +9.2"   # ln(MIN_ONE_PLUS_R) .. ln(1 + MAX_PERIODIC_RATE)


@dataclass(frozen=True)
class ZeroCurve:
    """Pillars (tenor in years, continuously compounded zero rate), validated."""
    tenors: Tuple[float, ...]
    rates: Tuple[float, ...]

    def __post_init__(self) -> None:
        tenors, rates = tuple(self.tenors), tuple(self.rates)
        object.__setattr__(self, "tenors", tenors)
        object.__setattr__(self, "rates", rates)
        if not tenors:
            raise ValueError("curve needs at least one pillar")
        if len(tenors) != len(rates):
            raise ValueError("curve has %d tenors but %d rates" % (len(tenors), len(rates)))
        for k, (t, z) in enumerate(zip(tenors, rates), start=1):
            if not isinstance(t, (int, float)) or not math.isfinite(t) or t <= 0:
                raise ValueError("pillar %d: tenor must be a finite number > 0; got %r" % (k, t))
            if not isinstance(z, (int, float)) or not math.isfinite(z):
                raise ValueError("pillar %d: zero rate must be a finite number; got %r" % (k, z))
        for k in range(1, len(tenors)):
            if tenors[k] == tenors[k - 1]:
                raise ValueError("duplicate tenor %r (pillars %d and %d)"
                                 % (tenors[k], k, k + 1))
            if tenors[k] < tenors[k - 1]:
                raise ValueError("tenors must be sorted ascending: pillar %d (%r) comes after "
                                 "pillar %d (%r)" % (k + 1, tenors[k], k, tenors[k - 1]))

    @classmethod
    def from_pillars(cls, pillars: Sequence[Tuple[float, float]]) -> "ZeroCurve":
        return cls(tuple(p[0] for p in pillars), tuple(p[1] for p in pillars))

    def zero_rate(self, t: float) -> float:
        """Interpolated zero rate at tenor t (flat outside the pillar range)."""
        tenors, rates = self.tenors, self.rates
        if t <= tenors[0]:
            return rates[0]
        if t >= tenors[-1]:
            return rates[-1]
        hi = bisect_right(tenors, t)
        lo = hi - 1
        weight = (t - tenors[lo]) / (tenors[hi] - tenors[lo])
        return rates[lo] + weight * (rates[hi] - rates[lo])

    def discount_factor(self, t: float, z_spread: float = 0.0) -> float:
        return math.exp(-(self.zero_rate(t) + z_spread) * t)


def _flow_years(profile: FlowProfile, settlement: date) -> List[float]:
    return [(cf.date - settlement).days / DAYS_IN_YEAR for cf in profile.cashflows]


def dirty_price_from_curve(bond: FixedRateBond, curve: ZeroCurve, settlement: date,
                           z_spread: float = 0.0,
                           profile: Optional[FlowProfile] = None) -> float:
    """sum c_j * exp(-(z(t_j) + s) * t_j), per 100 face."""
    if not math.isfinite(z_spread):
        raise ValueError("z_spread must be finite; got %r" % (z_spread,))
    if profile is None:
        profile = build_profile(bond, settlement)
    try:
        return sum(a * math.exp(-(curve.zero_rate(t) + z_spread) * t)
                   for a, t in zip(profile.amounts, _flow_years(profile, settlement)))
    except OverflowError:
        return math.inf


def price_from_curve(bond: FixedRateBond, curve: ZeroCurve, settlement: date,
                     z_spread: float = 0.0,
                     profile: Optional[FlowProfile] = None) -> float:
    """Clean price (dirty minus accrued) implied by the curve plus `z_spread`."""
    if profile is None:
        profile = build_profile(bond, settlement)
    return dirty_price_from_curve(bond, curve, settlement, z_spread, profile) - profile.accrued


@dataclass(frozen=True)
class ZSpreadSolution:
    z_spread: float          # continuously compounded, decimal (0.01 = 100 bp)
    iterations: int
    used_bisection: bool


def z_spread_from_price(bond: FixedRateBond, curve: ZeroCurve, settlement: date,
                        clean_price: float,
                        profile: Optional[FlowProfile] = None) -> ZSpreadSolution:
    """Parallel shift s of the zero curve that reprices the bond to `clean_price`."""
    _check_price(clean_price)
    if profile is None:
        profile = build_profile(bond, settlement)
    years = _flow_years(profile, settlement)
    # fold the curve into the amounts: b_j = c_j * exp(-z(t_j) * t_j)
    shifted = [a * math.exp(-curve.zero_rate(t) * t) for a, t in zip(profile.amounts, years)]
    try:
        root = solve_periodic_rate(years, shifted, clean_price + profile.accrued)
    except ValueError:
        raise ValueError("price %r cannot be matched by any z-spread (searched %s)"
                         % (clean_price, MAX_ABS_Z_SPREAD))
    return ZSpreadSolution(math.log1p(root.rate), root.iterations, root.used_bisection)
