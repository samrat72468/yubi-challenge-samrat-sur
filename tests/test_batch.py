"""Batch (NumPy) engine must agree with the scalar engine."""
from __future__ import annotations

import random
from datetime import date, timedelta

import numpy as np
import pytest
from hypothesis import given, settings, strategies as st

from bondengine.batch import (
    STATUS_INVALID_PRICE, STATUS_OK, STATUS_UNREACHABLE, ProfileBatch,
    clean_price_from_yield_batch, dirty_price_from_yield_batch, pack_profiles,
    risk_from_yield_batch, solve_periodic_rates, yield_from_price_batch,
)
from bondengine.bond import FixedRateBond
from bondengine.calendar import BusinessDayConvention
from bondengine.daycount import DayCount
from bondengine.pricing import (
    build_profile, clean_price_from_yield, convexity, dirty_price_from_yield, dv01,
    macaulay_duration, modified_duration, solve_periodic_rate, yield_from_price,
)
from test_pricing_invariants import bonds_with_settlement

N_RANDOM = 10_000


def random_cases(n, seed):
    """n random (bond, settlement, yield) triples from a seeded stdlib RNG."""
    rng = random.Random(seed)
    cases = []
    while len(cases) < n:
        issue = date(2000, 1, 1) + timedelta(days=rng.randint(0, 365 * 40))
        days = rng.randint(30, 365 * rng.choice([2, 5, 10, 30, 50]))
        maturity = issue + timedelta(days=days)
        coupon = 0.0 if rng.random() < 0.1 else rng.uniform(0.0, 0.15)
        bond = FixedRateBond("R%d" % len(cases), issue, maturity, coupon, 100.0,
                             rng.choice([1, 2, 4, 12]), rng.choice(list(DayCount)),
                             rng.choice(list(BusinessDayConvention)), rng.random() < 0.3)
        settlement = issue + timedelta(days=rng.randint(0, days - 1))
        cases.append((bond, settlement, rng.uniform(-0.005, 0.5)))
    return cases


@pytest.fixture(scope="module")
def big():
    cases = random_cases(N_RANDOM, seed=20240607)
    profiles = [build_profile(b, s) for b, s, _ in cases]
    return cases, pack_profiles(profiles), np.array([y for _, _, y in cases])


def test_batch_price_matches_scalar_on_10000_random_bonds(big):
    cases, batch, ys = big
    dirty = dirty_price_from_yield_batch(batch, ys)
    clean = clean_price_from_yield_batch(batch, ys)
    scalar_dirty = np.array([dirty_price_from_yield(b, s, y) for b, s, y in cases])
    scalar_clean = np.array([clean_price_from_yield(b, s, y) for b, s, y in cases])
    assert np.abs(dirty - scalar_dirty).max() < 1e-9
    assert np.abs(clean - scalar_clean).max() < 1e-9
    assert np.allclose(batch.accrued, dirty - clean, atol=1e-9)


def test_batch_yield_matches_scalar_on_10000_random_bonds(big):
    cases, batch, ys = big
    prices = np.array([clean_price_from_yield(b, s, y) for b, s, y in cases])
    sol = yield_from_price_batch(batch, prices)
    assert (sol.status == STATUS_OK).all()
    scalar = np.array([yield_from_price(b, s, p).ytm for (b, s, _), p in zip(cases, prices)])
    assert np.abs(sol.ytm - scalar).max() < 1e-9
    assert np.abs(sol.ytm - ys).max() < 1e-9           # and both recover the true yield
    assert sol.iterations.max() <= 60


def test_batch_risk_matches_scalar(big):
    cases, batch, ys = big
    rows = np.arange(0, N_RANDOM, 5)
    sub = batch.take(rows)
    dirty, mac, mod, cvx, dv = risk_from_yield_batch(sub, ys[rows])
    for k, i in enumerate(rows):
        b, s, y = cases[i]
        assert mac[k] == pytest.approx(macaulay_duration(b, s, y), rel=1e-9)
        assert mod[k] == pytest.approx(modified_duration(b, s, y), rel=1e-9)
        assert cvx[k] == pytest.approx(convexity(b, s, y), rel=1e-9)
        assert dv[k] == pytest.approx(dv01(b, s, y), rel=1e-9)
        assert dirty[k] == pytest.approx(dirty_price_from_yield(b, s, y), rel=1e-12)


def test_forced_bad_start_uses_bisection_and_still_matches_scalar(big):
    cases, batch, ys = big
    rows = np.arange(0, 600)
    sub = batch.take(rows)
    targets = dirty_price_from_yield_batch(sub, ys[rows])
    rate, iters, used, status = solve_periodic_rates(
        sub.times, sub.amounts, targets, initial_rate=np.full(rows.size, 2.0))
    assert (status == STATUS_OK).all()
    assert used.mean() > 0.5                             # most rows must have fallen back
    for k in range(0, 600, 20):
        p = build_profile(cases[k][0], cases[k][1])
        ref = solve_periodic_rate(p.times, p.amounts, targets[k], initial_rate=2.0)
        assert rate[k] == pytest.approx(ref.rate, abs=1e-10)
        assert bool(used[k]) == ref.used_bisection
    assert np.abs(rate * sub.frequency - ys[rows]).max() < 1e-9


def test_invalid_and_unreachable_prices_flagged_not_raised():
    b = FixedRateBond("X", date(2024, 6, 15), date(2026, 6, 15), 0.05, 100.0, 1, "ACT/ACT_ICMA")
    s = date(2024, 6, 15)
    batch = pack_profiles([build_profile(b, s)] * 6)
    prices = np.array([99.0, 0.0, -5.0, np.nan, 1e15, 1e-300])
    sol = yield_from_price_batch(batch, prices)
    assert list(sol.status) == [STATUS_OK, STATUS_INVALID_PRICE, STATUS_INVALID_PRICE,
                                STATUS_INVALID_PRICE, STATUS_UNREACHABLE, STATUS_UNREACHABLE]
    assert np.isfinite(sol.ytm[0]) and np.isnan(sol.ytm[1:]).all()
    for bad in (0.0, -5.0, np.nan, 1e15, 1e-300):       # scalar engine rejects the same rows
        with pytest.raises(ValueError):
            yield_from_price(b, s, bad)
    assert sol.ytm[0] == pytest.approx(yield_from_price(b, s, 99.0).ytm, abs=1e-12)


def test_invalid_yield_gives_nan():
    b = FixedRateBond("X", date(2024, 6, 15), date(2026, 6, 15), 0.05, 100.0, 2, "30/360")
    batch = pack_profiles([build_profile(b, date(2024, 6, 15))] * 3)
    out = dirty_price_from_yield_batch(batch, np.array([0.05, -2.0, np.nan]))
    assert np.isfinite(out[0]) and np.isnan(out[1:]).all()


def test_batch_is_deterministic_and_row_independent(big):
    cases, batch, ys = big
    a = dirty_price_from_yield_batch(batch, ys)
    assert np.array_equal(a, dirty_price_from_yield_batch(batch, ys))
    p = clean_price_from_yield_batch(batch, ys)
    s1, s2 = yield_from_price_batch(batch, p), yield_from_price_batch(batch, p)
    assert np.array_equal(s1.ytm, s2.ytm) and np.array_equal(s1.iterations, s2.iterations)
    # a bond priced alone (narrow padding) equals the same bond inside the wide batch
    i = int(np.argmin(batch.lengths))
    alone = dirty_price_from_yield_batch(batch.take(np.array([i])), ys[i:i + 1])
    assert alone[0] == pytest.approx(a[i], abs=1e-12)


def test_pack_and_take_shapes():
    cases = random_cases(50, seed=1)
    profiles = [build_profile(b, s) for b, s, _ in cases]
    batch = pack_profiles(profiles)
    assert batch.size == 50
    assert batch.times.shape == (50, int(batch.lengths.max()))
    for i, p in enumerate(profiles):
        k = batch.lengths[i]
        assert k == len(p.times)
        assert list(batch.times[i, :k]) == list(p.times)
        assert not batch.amounts[i, k:].any() and not batch.times[i, k:].any()
    short = batch.take(np.array([int(np.argmin(batch.lengths))]))
    assert short.times.shape[1] == int(batch.lengths.min())


@settings(derandomize=True, max_examples=40, deadline=None)
@given(st.lists(st.tuples(bonds_with_settlement(), st.floats(min_value=-0.005, max_value=0.5)),
                min_size=1, max_size=12))
def test_property_batch_equals_scalar(items):
    profiles = [build_profile(b, s) for (b, s), _ in items]
    batch = pack_profiles(profiles)
    ys = np.array([y for _, y in items])
    dirty = dirty_price_from_yield_batch(batch, ys)
    for k, ((b, s), y) in enumerate(items):
        assert dirty[k] == pytest.approx(dirty_price_from_yield(b, s, y), abs=1e-9)
    sol = yield_from_price_batch(batch, dirty - batch.accrued)
    assert (sol.status == STATUS_OK).all()
    assert np.abs(sol.ytm - ys).max() < 1e-9
