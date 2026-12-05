"""Bond pricing under the street (periodic-compounding) yield convention.

Conventions used throughout (documented here once):

* Prices, accrued interest and DV01 are quoted PER 100 OF FACE, so that
  dirty = clean + accrued holds in the same units. `cashflows()` alone returns
  currency amounts (scaled by `bond.face`).
* Yields are annual decimals compounded `frequency` times a year; the periodic
  rate is r = y / frequency.
* Regular coupon = 100 * coupon_rate / frequency for every day count. The day
  count only decides what FRACTION of the current period has elapsed:
        e = yearfrac(period start, settlement) / yearfrac(period start, period end)
  so accrued = coupon * e is always below one full coupon. A short first stub
  pays the proportional coupon  q = yearfrac(issue, c1) / yearfrac(ref start, c1)
  where the reference period is the full regular period the stub belongs to.
* Dirty price (street convention), flows c_j at times t_j measured in periods:
        t_0 = w = q * (1 - e)  (fraction of a period until the next coupon)
        t_j = w + j
        dirty = sum_j c_j / (1 + r) ** t_j
  The first coupon is received in full by the buyer, which is why accrued is
  subtracted to get the clean price.
* Dates used for pricing are the SCHEDULED (unadjusted) coupon dates. Business-
  day adjustment only moves the payment date reported by `cashflows()`.
* Settlement ON a coupon date: that coupon already belongs to the seller, so
  accrued = 0 and the first flow is the NEXT coupon (w = q of the next period).
"""
from __future__ import annotations

import math
from bisect import bisect_right
from dataclasses import dataclass
from datetime import date
from typing import AbstractSet, List, Optional, Sequence, Tuple

from .bond import FixedRateBond
from .daycount import days_between, year_fraction

PAR = 100.0
BP = 1e-4

PRICE_TOL = 1e-12       # solver tolerance on |PV - target| (relative above 1.0)
MAX_NEWTON = 50
MAX_BISECT = 200
MIN_ONE_PLUS_R = 1e-6   # periodic yield must stay above -99.9999%
MAX_PERIODIC_RATE = 1e4


# --------------------------------------------------------------------------
# Cash flows
# --------------------------------------------------------------------------

@dataclass(frozen=True)
class Cashflow:
    date: date            # scheduled (unadjusted) date used for pricing
    payment_date: date    # business-day adjusted date cash actually moves
    amount: float         # currency units (coupon, plus face on the last flow)


@dataclass(frozen=True)
class FlowProfile:
    """Everything the pricing maths needs for one bond at one settlement."""
    cashflows: Tuple[Cashflow, ...]
    times: Tuple[float, ...]     # t_j in coupon periods from settlement
    amounts: Tuple[float, ...]   # c_j per 100 face
    accrued: float               # per 100 face
    frequency: int


def _check_settlement(bond: FixedRateBond, settlement: date) -> None:
    if settlement < bond.issue_date:
        raise ValueError("settlement %s is before issue date %s"
                         % (settlement, bond.issue_date))
    if settlement >= bond.maturity_date:
        raise ValueError("settlement %s is on or after maturity %s; nothing left to price"
                         % (settlement, bond.maturity_date))


def _share(bond: FixedRateBond, ref: Tuple[date, date],
           num: Tuple[date, date], den: Tuple[date, date]) -> float:
    """Day-count fraction of `num` relative to `den` (both inside `ref`).

    If the convention collapses (e.g. 30/360 gives 0 for 30 Jan -> 31 Jan, or
    gives the same value one day before the end) fall back to the ratio of
    actual days, so that the share stays inside [0, 1) and the first flow is
    always strictly in the future.
    """
    n = year_fraction(bond.day_count, num[0], num[1], ref[0], ref[1], bond.frequency)
    d = year_fraction(bond.day_count, den[0], den[1], ref[0], ref[1], bond.frequency)
    if d > 0 and (n < d or (n == d and num[1] == den[1])):
        return n / d
    return days_between(*num) / days_between(*den)


def build_profile(bond: FixedRateBond, settlement: date,
                  holidays: Optional[AbstractSet[date]] = None) -> FlowProfile:
    """Future cash flows of `bond` as seen from `settlement`."""
    _check_settlement(bond, settlement)
    sched = bond.schedule(holidays)
    accrual = sched.accrual_dates
    n = sched.num_periods
    # Current period i0: accrual[i0] <= settlement < accrual[i0 + 1].
    i0 = bisect_right(accrual, settlement) - 1
    coupon_unit = PAR * bond.coupon_rate / bond.frequency
    scale = bond.face / PAR

    flows: List[Cashflow] = []
    times: List[float] = []
    amounts: List[float] = []
    accrued = 0.0
    w = 0.0
    for i in range(i0, n):
        start, end = sched.period(i)
        ref = sched.reference_period(i)
        # q = 1 for regular periods; < 1 for the short first stub.
        if i == 0 and sched.short_first_stub:
            q = _share(bond, ref, (start, end), (ref[0], end))
        else:
            q = 1.0
        if i == i0:
            e = _share(bond, ref, (start, settlement), (start, end))
            accrued = coupon_unit * q * e
            w = q * (1.0 - e)
        amount = coupon_unit * q + (PAR if i == n - 1 else 0.0)
        amounts.append(amount)
        times.append(w + (i - i0))
        flows.append(Cashflow(end, sched.payment_dates[i], amount * scale))
    return FlowProfile(tuple(flows), tuple(times), tuple(amounts), accrued,
                       bond.frequency)


def cashflows(bond: FixedRateBond, settlement: date,
              holidays: Optional[AbstractSet[date]] = None) -> List[Cashflow]:
    """Future flows only (strictly after settlement), in currency units."""
    return list(build_profile(bond, settlement, holidays).cashflows)


def accrued_interest(bond: FixedRateBond, settlement: date) -> float:
    """Interest earned since the last coupon date, per 100 face."""
    return build_profile(bond, settlement).accrued


# --------------------------------------------------------------------------
# Price from yield
# --------------------------------------------------------------------------

def _periodic_rate(ytm: float, frequency: int) -> float:
    r = ytm / frequency
    if not math.isfinite(r) or r <= -1.0:
        raise ValueError("yield %r is invalid: periodic yield y/f must be > -100%%" % (ytm,))
    return r


def _pv(profile_times: Sequence[float], amounts: Sequence[float], r: float) -> float:
    """sum c_j / (1 + r) ** t_j  (inf on overflow)."""
    v = 1.0 / (1.0 + r)
    try:
        return sum(a * v ** t for a, t in zip(amounts, profile_times))
    except OverflowError:
        return math.inf


def _pv_and_slope(times: Sequence[float], amounts: Sequence[float],
                  r: float) -> Tuple[float, float]:
    """PV and its derivative d PV / d r = -sum c_j t_j (1 + r) ** -(t_j + 1)."""
    v = 1.0 / (1.0 + r)
    pv = 0.0
    slope = 0.0
    try:
        for a, t in zip(amounts, times):
            term = a * v ** t
            pv += term
            slope -= term * t * v
    except OverflowError:
        return math.inf, -math.inf
    return pv, slope


def dirty_price_from_yield(bond: FixedRateBond, settlement: date, ytm: float) -> float:
    """Full price (clean + accrued), per 100 face."""
    profile = build_profile(bond, settlement)
    return _pv(profile.times, profile.amounts, _periodic_rate(ytm, bond.frequency))


def dirty_price_from_profile(profile: FlowProfile, ytm: float) -> float:
    """Dirty price from an already-built `FlowProfile` (skips schedule work).

    Same maths as `dirty_price_from_yield`; useful when one bond is priced at
    many yields, and for benchmarking the pure discounting arithmetic.
    """
    return _pv(profile.times, profile.amounts, _periodic_rate(ytm, profile.frequency))


def clean_price_from_yield(bond: FixedRateBond, settlement: date, ytm: float) -> float:
    """Quoted price: dirty price minus accrued interest, per 100 face."""
    profile = build_profile(bond, settlement)
    dirty = _pv(profile.times, profile.amounts, _periodic_rate(ytm, bond.frequency))
    return dirty - profile.accrued


# --------------------------------------------------------------------------
# Yield from price: Newton-Raphson with bisection fallback
# --------------------------------------------------------------------------

@dataclass(frozen=True)
class RootResult:
    rate: float               # periodic rate r
    iterations: int           # Newton + bisection steps used
    used_bisection: bool      # True if Newton failed and bisection finished


@dataclass(frozen=True)
class YieldSolution:
    ytm: float                # annual yield, decimal
    iterations: int
    used_bisection: bool


def _initial_rate(times: Sequence[float], amounts: Sequence[float], target: float) -> float:
    """Zero-rate guess: choose r so that a single payment of sum(c) at the
    cash-weighted average time t_bar is worth `target`. Exact for zero-coupons."""
    total = sum(amounts)
    t_bar = sum(a * t for a, t in zip(amounts, times)) / total
    return (total / target) ** (1.0 / t_bar) - 1.0


def _bracket(times, amounts, target, lo, hi):
    """Expand to an interval (lo, hi) with PV(lo) > target > PV(hi).

    PV is strictly decreasing in r with PV -> inf as r -> -1 and PV -> 0 as
    r -> inf, so a root exists for any positive target; only numerical limits
    (periodic yield below -99.9999% or above 1e6 %) make a price unreachable.
    """
    if lo is None:
        x = hi if hi is not None else 0.0
        while True:
            x = -1.0 + (1.0 + x) / 2.0           # halve the distance to -100%
            if 1.0 + x < MIN_ONE_PLUS_R:
                raise ValueError("price %r unreachable: requires a periodic yield "
                                 "below -99.9999%%" % target)
            if _pv(times, amounts, x) > target:
                lo = x
                break
            hi = x if hi is None else min(hi, x)
    if hi is None:
        x = max(lo, 0.0)
        while True:
            x = 2.0 * x + 0.01                   # grow geometrically
            if x > MAX_PERIODIC_RATE:
                raise ValueError("price %r unreachable: requires an absurdly high "
                                 "yield (periodic > 1e6 %%)" % target)
            if _pv(times, amounts, x) < target:
                hi = x
                break
            lo = max(lo, x)
    return lo, hi


def solve_periodic_rate(times: Sequence[float], amounts: Sequence[float], target: float,
                        initial_rate: Optional[float] = None) -> RootResult:
    """Find r with sum c_j (1 + r) ** -t_j == target.

    PV(r) is convex and decreasing, so Newton started left of the root climbs
    monotonically to it; started right of the root a step can overshoot below
    -100%. We track a bracket [lo, hi] (PV(lo) > target > PV(hi)) from every
    evaluation and abandon Newton for bisection when a step leaves the bracket,
    hits a zero/non-finite slope, stalls, or runs out of iterations.
    """
    tol = PRICE_TOL * max(1.0, target)
    r = _initial_rate(times, amounts, target) if initial_rate is None else initial_rate
    lo: Optional[float] = None   # PV(lo) > target
    hi: Optional[float] = None   # PV(hi) < target
    iterations = 0
    for _ in range(MAX_NEWTON):
        if not (-1.0 + MIN_ONE_PLUS_R <= r <= MAX_PERIODIC_RATE):
            break                                    # start/step outside valid domain
        iterations += 1
        pv, slope = _pv_and_slope(times, amounts, r)
        gap = pv - target
        if abs(gap) <= tol:
            return RootResult(r, iterations, False)
        if gap > 0:
            lo = r if lo is None else max(lo, r)
        else:
            hi = r if hi is None else min(hi, r)
        if not math.isfinite(slope) or slope == 0.0 or not math.isfinite(gap):
            break
        nxt = r - gap / slope
        if not math.isfinite(nxt):
            break
        if lo is not None and hi is not None and not (lo < nxt < hi):
            break                                    # left the bracket
        if abs(nxt - r) <= 1e-16 * max(1.0, abs(r)):
            break                                    # stalled below tolerance
        r = nxt

    lo, hi = _bracket(times, amounts, target, lo, hi)
    mid = 0.5 * (lo + hi)
    for _ in range(MAX_BISECT):
        iterations += 1
        mid = 0.5 * (lo + hi)
        gap = _pv(times, amounts, mid) - target
        if abs(gap) <= tol:
            break
        if gap > 0:
            lo = mid
        else:
            hi = mid
        if hi - lo <= 4e-16 * max(1.0, abs(mid)):
            break                                    # float resolution reached
    return RootResult(mid, iterations, True)


def _solve_dirty(profile: FlowProfile, dirty: float) -> YieldSolution:
    result = solve_periodic_rate(profile.times, profile.amounts, dirty)
    return YieldSolution(result.rate * profile.frequency, result.iterations,
                         result.used_bisection)


def _check_price(price: float) -> None:
    if not isinstance(price, (int, float)) or not math.isfinite(price) or price <= 0:
        raise ValueError("price must be a positive finite number; got %r" % (price,))


def yield_from_dirty_profile(profile: FlowProfile, dirty_price: float) -> YieldSolution:
    """Yield solver on an already-built `FlowProfile` (dirty price per 100)."""
    _check_price(dirty_price)
    return _solve_dirty(profile, dirty_price)


def yield_from_price(bond: FixedRateBond, settlement: date,
                     clean_price: float) -> YieldSolution:
    """Yield to maturity (annual, compounded at the bond's frequency) that
    reproduces `clean_price` (per 100 face)."""
    _check_price(clean_price)
    profile = build_profile(bond, settlement)
    return _solve_dirty(profile, clean_price + profile.accrued)


def yield_from_dirty_price(bond: FixedRateBond, settlement: date,
                           dirty_price: float) -> YieldSolution:
    _check_price(dirty_price)
    return _solve_dirty(build_profile(bond, settlement), dirty_price)


# --------------------------------------------------------------------------
# Price sensitivity ("elasticity"): duration, convexity, DV01
# --------------------------------------------------------------------------

def _risk(profile: FlowProfile, ytm: float) -> Tuple[float, float, float, float]:
    """(dirty, macaulay, modified, convexity) from analytic sums.

    With v = 1/(1+r), P = sum c v^t:
      Macaulay   = sum t c v^t / (P f)                  (years)
      Modified   = Macaulay / (1 + r)  = -(1/P) dP/dy
      Convexity  = sum t (t+1) c v^(t+2) / (P f^2)      (years^2) = (1/P) d2P/dy2
    """
    f = profile.frequency
    r = _periodic_rate(ytm, f)
    v = 1.0 / (1.0 + r)
    pv = s1 = s2 = 0.0
    for a, t in zip(profile.amounts, profile.times):
        term = a * v ** t
        pv += term
        s1 += t * term
        s2 += t * (t + 1.0) * term
    macaulay = s1 / (pv * f)
    return pv, macaulay, macaulay * v, s2 * v * v / (pv * f * f)


def macaulay_duration(bond: FixedRateBond, settlement: date, ytm: float) -> float:
    """PV-weighted average time to cash flows, in years."""
    return _risk(build_profile(bond, settlement), ytm)[1]


def modified_duration(bond: FixedRateBond, settlement: date, ytm: float) -> float:
    """Percentage price change per unit yield change: -(1/P) dP/dy."""
    return _risk(build_profile(bond, settlement), ytm)[2]


def convexity(bond: FixedRateBond, settlement: date, ytm: float) -> float:
    """(1/P) d2P/dy2 in years^2; always > 0 for a fixed-rate bond."""
    return _risk(build_profile(bond, settlement), ytm)[3]


def dv01(bond: FixedRateBond, settlement: date, ytm: float) -> float:
    """Dirty-price drop for a +1 bp yield move, per 100 face."""
    pv, _, modified, _ = _risk(build_profile(bond, settlement), ytm)
    return modified * pv * BP


# --------------------------------------------------------------------------
# One-call analytics used by the CLI
# --------------------------------------------------------------------------

@dataclass(frozen=True)
class PriceResult:
    clean: float
    dirty: float
    accrued: float
    ytm: float
    macaulay_duration: float
    modified_duration: float
    convexity: float
    dv01: float
    iterations: int           # solver steps (0 when yield was given)
    used_bisection: bool


def price_bond(bond: FixedRateBond, settlement: date,
               ytm: Optional[float] = None,
               clean_price: Optional[float] = None,
               profile: Optional[FlowProfile] = None) -> PriceResult:
    """Full analytics from EITHER a yield or a clean price (exactly one).

    Pass a prebuilt `profile` to avoid rebuilding the schedule when the caller
    (e.g. the CLI's curve step) needs it as well.
    """
    if (ytm is None) == (clean_price is None):
        raise ValueError("provide exactly one of ytm or clean_price")
    if profile is None:
        profile = build_profile(bond, settlement)
    iterations, used_bisection = 0, False
    if ytm is None:
        _check_price(clean_price)
        solution = _solve_dirty(profile, clean_price + profile.accrued)
        ytm, iterations, used_bisection = (solution.ytm, solution.iterations,
                                           solution.used_bisection)
    dirty, mac, mod, cvx = _risk(profile, ytm)
    return PriceResult(dirty - profile.accrued, dirty, profile.accrued, ytm, mac, mod,
                       cvx, mod * dirty * BP, iterations, used_bisection)
