"""Vectorised (NumPy) pricing and yield solving for many bonds at once.

Why it is fast: the per-bond work (schedule, day counts) is done once in Python
to build a `FlowProfile`; after that pricing is pure arithmetic on arrays. Flows
of N bonds are packed into an N x K matrix (K = longest bond; shorter bonds are
padded with amount 0 and time 0, which add nothing to any sum). Then

    dirty_i = sum_j  c_ij * (1 + r_i) ** (-t_ij)         r_i = y_i / f_i

is one `exp` over the matrix, evaluated as exp(-t * log1p(r)) with one log per
bond. The yield solver is the scalar one (Newton on a convex, decreasing PV
with analytic slope, bracket tracking, bisection fallback) run on all rows at
once; rows leave the Newton loop as they converge and the few that fail it are
finished by a masked bisection. Results agree with the scalar engine to ~1e-9.

All functions are pure: arrays in, arrays out, no shared state.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Sequence, Tuple

import numpy as np

from .pricing import (FlowProfile, MAX_BISECT, MAX_NEWTON, MAX_PERIODIC_RATE,
                      MIN_ONE_PLUS_R, PRICE_TOL, BP)

STATUS_OK = 0
STATUS_INVALID_PRICE = 1     # price <= 0, NaN or infinite
STATUS_UNREACHABLE = 2       # no yield inside the numerical limits reproduces the price


@dataclass(frozen=True)
class ProfileBatch:
    """N bonds' future flows as padded matrices (per 100 face, times in periods)."""
    times: np.ndarray        # (N, K) float64, padded with 0
    amounts: np.ndarray      # (N, K) float64, padded with 0
    accrued: np.ndarray      # (N,)  float64
    frequency: np.ndarray    # (N,)  float64
    lengths: np.ndarray      # (N,)  int64, number of real flows per row

    @property
    def size(self) -> int:
        return int(self.times.shape[0])

    def take(self, rows: np.ndarray) -> "ProfileBatch":
        """Sub-batch of `rows`, trimmed to the longest selected bond (saves work)."""
        width = int(self.lengths[rows].max()) if len(rows) else 0
        return ProfileBatch(self.times[rows, :width], self.amounts[rows, :width],
                            self.accrued[rows], self.frequency[rows], self.lengths[rows])


def pack_profiles(profiles: Sequence[FlowProfile]) -> ProfileBatch:
    """Pack scalar flow profiles into padded matrices."""
    n = len(profiles)
    lengths = np.fromiter((len(p.times) for p in profiles), dtype=np.int64, count=n)
    width = int(lengths.max()) if n else 0
    times = np.zeros((n, width))
    amounts = np.zeros((n, width))
    for i, p in enumerate(profiles):
        k = lengths[i]
        times[i, :k] = p.times
        amounts[i, :k] = p.amounts
    accrued = np.fromiter((p.accrued for p in profiles), dtype=np.float64, count=n)
    freq = np.fromiter((p.frequency for p in profiles), dtype=np.float64, count=n)
    return ProfileBatch(times, amounts, accrued, freq, lengths)


# --------------------------------------------------------------------------
# Price from yield
# --------------------------------------------------------------------------

def _pv(times: np.ndarray, amounts: np.ndarray, r: np.ndarray) -> np.ndarray:
    """sum_j c_j (1+r)^-t_j per row (inf on overflow)."""
    with np.errstate(over="ignore", invalid="ignore"):
        discount = np.exp(-times * np.log1p(r)[:, None])
        return np.einsum("ij,ij->i", amounts, discount)


def _pv_and_slope(times: np.ndarray, amounts: np.ndarray, r: np.ndarray):
    """PV and d PV / d r = -sum c t (1+r)^-(t+1) per row."""
    with np.errstate(over="ignore", invalid="ignore"):
        term = amounts * np.exp(-times * np.log1p(r)[:, None])
        return term.sum(axis=1), -np.einsum("ij,ij->i", term, times) / (1.0 + r)


def dirty_price_from_yield_batch(batch: ProfileBatch, ytm: np.ndarray) -> np.ndarray:
    """Dirty prices per 100 face; NaN where the periodic yield y/f is <= -100%."""
    ytm = np.asarray(ytm, dtype=np.float64)
    r = ytm / batch.frequency
    bad = ~np.isfinite(r) | (r <= -1.0)
    out = _pv(batch.times, batch.amounts, np.where(bad, 0.0, r))
    return np.where(bad, np.nan, out)


def clean_price_from_yield_batch(batch: ProfileBatch, ytm: np.ndarray) -> np.ndarray:
    return dirty_price_from_yield_batch(batch, ytm) - batch.accrued


def risk_from_yield_batch(batch: ProfileBatch, ytm: np.ndarray):
    """(dirty, macaulay, modified, convexity, dv01) arrays; same formulas as the
    scalar `pricing._risk`."""
    ytm = np.asarray(ytm, dtype=np.float64)
    f = batch.frequency
    r = ytm / f
    v = 1.0 / (1.0 + r)
    with np.errstate(over="ignore", invalid="ignore"):
        term = batch.amounts * np.exp(-batch.times * np.log1p(r)[:, None])
        pv = term.sum(axis=1)
        s1 = np.einsum("ij,ij->i", term, batch.times)
        s2 = np.einsum("ij,ij->i", term, batch.times * (batch.times + 1.0))
        macaulay = s1 / (pv * f)
        modified = macaulay * v
        convexity = s2 * v * v / (pv * f * f)
    return pv, macaulay, modified, convexity, modified * pv * BP


# --------------------------------------------------------------------------
# Yield from price: vectorised Newton with masked bisection fallback
# --------------------------------------------------------------------------

@dataclass(frozen=True)
class BatchYieldSolution:
    ytm: np.ndarray            # annual yield, NaN where status != OK
    iterations: np.ndarray     # Newton + bisection steps per row
    used_bisection: np.ndarray # bool per row
    status: np.ndarray         # STATUS_* per row


def _bracket_and_bisect(times, amounts, target, tol, lo, hi):
    """Finish rows Newton could not: expand to a bracket, then bisect (masked).

    Returns (rate, iterations_added, status) for these rows.
    """
    n = target.shape[0]
    status = np.zeros(n, dtype=np.int8)
    iters = np.zeros(n, dtype=np.int64)

    # --- find lo with PV(lo) > target (halve the distance to -100%) ---
    need = ~np.isfinite(lo)
    x = np.where(np.isfinite(hi), hi, 0.0)
    for _ in range(64):
        idx = np.nonzero(need)[0]
        if idx.size == 0:
            break
        xs = -1.0 + (1.0 + x[idx]) / 2.0
        x[idx] = xs
        too_far = (1.0 + xs) < MIN_ONE_PLUS_R
        status[idx[too_far]] = STATUS_UNREACHABLE
        need[idx[too_far]] = False
        live = idx[~too_far]
        if live.size:
            above = _pv(times[live], amounts[live], x[live]) > target[live]
            lo[live[above]] = x[live[above]]
            need[live[above]] = False
            below = live[~above]
            hi[below] = np.minimum(hi[below], x[below])

    # --- find hi with PV(hi) < target (grow geometrically) ---
    need = ~np.isfinite(hi) & (status == STATUS_OK)
    x = np.maximum(np.where(np.isfinite(lo), lo, 0.0), 0.0)
    for _ in range(64):
        idx = np.nonzero(need)[0]
        if idx.size == 0:
            break
        xs = 2.0 * x[idx] + 0.01
        x[idx] = xs
        too_far = xs > MAX_PERIODIC_RATE
        status[idx[too_far]] = STATUS_UNREACHABLE
        need[idx[too_far]] = False
        live = idx[~too_far]
        if live.size:
            below = _pv(times[live], amounts[live], x[live]) < target[live]
            hi[live[below]] = x[live[below]]
            need[live[below]] = False
            above = live[~below]
            lo[above] = np.maximum(lo[above], x[above])

    status[need] = STATUS_UNREACHABLE      # safety: never leave a row half-bracketed

    # --- bisection on the bracketed rows ---
    rate = np.full(n, np.nan)
    live = np.nonzero(status == STATUS_OK)[0]
    for _ in range(MAX_BISECT):
        if live.size == 0:
            break
        iters[live] += 1
        mid = 0.5 * (lo[live] + hi[live])
        gap = _pv(times[live], amounts[live], mid) - target[live]
        rate[live] = mid
        done = (np.abs(gap) <= tol[live])
        positive = gap > 0
        lo[live] = np.where(~done & positive, mid, lo[live])
        hi[live] = np.where(~done & ~positive, mid, hi[live])
        done |= (hi[live] - lo[live]) <= 4e-16 * np.maximum(1.0, np.abs(mid))
        live = live[~done]
    return rate, iters, status


def solve_periodic_rates(times: np.ndarray, amounts: np.ndarray, target: np.ndarray,
                         initial_rate: Optional[np.ndarray] = None
                         ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Vectorised `pricing.solve_periodic_rate`.

    Returns (rate, iterations, used_bisection, status), one entry per row.
    """
    n = target.shape[0]
    rate = np.full(n, np.nan)
    iterations = np.zeros(n, dtype=np.int64)
    used_bisection = np.zeros(n, dtype=bool)
    status = np.zeros(n, dtype=np.int8)

    invalid = ~np.isfinite(target) | (target <= 0)
    status[invalid] = STATUS_INVALID_PRICE
    ids = np.nonzero(~invalid)[0]
    tgt = target[ids]
    tol = PRICE_TOL * np.maximum(1.0, tgt)
    ta, aa = times[ids], amounts[ids]
    if initial_rate is None:
        total = aa.sum(axis=1)
        t_bar = np.einsum("ij,ij->i", aa, ta) / total
        with np.errstate(all="ignore"):
            r = (total / tgt) ** (1.0 / t_bar) - 1.0
    else:
        r = np.asarray(initial_rate, dtype=np.float64)[ids].copy()
    lo = np.full(ids.size, -np.inf)       # unknown bracket ends are +-inf
    hi = np.full(ids.size, np.inf)

    fallback_ids, fallback_lo, fallback_hi = [], [], []

    def send_to_fallback(mask):
        if mask.any():
            fallback_ids.append(ids[mask])
            fallback_lo.append(lo[mask])
            fallback_hi.append(hi[mask])

    # rows whose starting point is already outside the valid domain
    out_of_domain = ~((r >= -1.0 + MIN_ONE_PLUS_R) & (r <= MAX_PERIODIC_RATE))
    send_to_fallback(out_of_domain)
    keep = ~out_of_domain
    ids, tgt, tol, ta, aa, r, lo, hi = (ids[keep], tgt[keep], tol[keep], ta[keep],
                                        aa[keep], r[keep], lo[keep], hi[keep])

    for _ in range(MAX_NEWTON):
        if ids.size == 0:
            break
        iterations[ids] += 1
        pv, slope = _pv_and_slope(ta, aa, r)
        gap = pv - tgt
        done = np.abs(gap) <= tol
        rate[ids[done]] = r[done]
        positive = gap > 0
        lo = np.where(positive, np.maximum(lo, r), lo)
        hi = np.where(~positive, np.minimum(hi, r), hi)
        with np.errstate(all="ignore"):
            nxt = r - gap / slope
            bad = ~np.isfinite(slope) | (slope == 0.0) | ~np.isfinite(gap) | ~np.isfinite(nxt)
            both = np.isfinite(lo) & np.isfinite(hi)
            bad |= both & ~((lo < nxt) & (nxt < hi))          # left the bracket
            bad |= np.abs(nxt - r) <= 1e-16 * np.maximum(1.0, np.abs(r))   # stalled
            bad |= ~((nxt >= -1.0 + MIN_ONE_PLUS_R) & (nxt <= MAX_PERIODIC_RATE))
        fall = ~done & bad
        send_to_fallback(fall)
        keep = ~done & ~bad
        ids, tgt, tol, ta, aa, r, lo, hi = (ids[keep], tgt[keep], tol[keep], ta[keep],
                                            aa[keep], nxt[keep], lo[keep], hi[keep])
    else:
        send_to_fallback(np.ones(ids.size, dtype=bool))          # out of iterations

    if fallback_ids:
        f_ids = np.concatenate(fallback_ids)
        b_rate, b_iters, b_status = _bracket_and_bisect(
            times[f_ids], amounts[f_ids], target[f_ids],
            PRICE_TOL * np.maximum(1.0, target[f_ids]),
            np.concatenate(fallback_lo), np.concatenate(fallback_hi))
        rate[f_ids] = b_rate
        iterations[f_ids] += b_iters
        used_bisection[f_ids] = True
        status[f_ids] = b_status
    return rate, iterations, used_bisection, status


def yield_from_price_batch(batch: ProfileBatch, clean_price: np.ndarray) -> BatchYieldSolution:
    """Yield to maturity for each row from its clean price (per 100 face).

    Rows with an invalid or unreachable price get NaN and a non-zero status
    instead of an exception (one bad row must not stop the batch).
    """
    clean_price = np.asarray(clean_price, dtype=np.float64)
    rate, iters, used, status = solve_periodic_rates(
        batch.times, batch.amounts, clean_price + batch.accrued)
    status = np.where(~np.isfinite(clean_price) | (clean_price <= 0),
                      STATUS_INVALID_PRICE, status).astype(np.int8)
    ytm = np.where(status == STATUS_OK, rate * batch.frequency, np.nan)
    return BatchYieldSolution(ytm, iters, used, status)
