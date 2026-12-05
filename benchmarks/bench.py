#!/usr/bin/env python3
"""Benchmarks for the bond pricing engine. Every number is measured here.

    python benchmarks/bench.py            # prints tables, writes benchmarks/results.md

Workload
  Universe: the bonds in data/bonds.csv (seed 42; generated if missing), each
  priced at settlement 2025-01-15 at six yields {-0.5%, 2%, 5%, 10%, 30%, 50%}.
  That gives U distinct (bond, yield) problems spanning every day count,
  frequency, stubs, zero-coupons, 30y/50y bonds and extreme yields. A run of
  N bonds cycles through the U problems (the arithmetic cost does not depend on
  whether rows are distinct; building U distinct schedules in Python for 1M rows
  would not fit the time budget - that Python-level step is timed separately).

Implementations
  scalar-engine  clean_price_from_yield(bond, ...)  - schedule + profile + PV
  scalar-pv      dirty_price_from_profile(profile)  - pure discounting loop
  vectorised     batch.dirty_price_from_yield_batch on padded NumPy matrices,
                 in chunks of 20,000 rows sorted by length; the time includes
                 gathering each chunk's matrices.
  Yield solving: scalar yield_from_dirty_profile vs batch.yield_from_price_batch.

Timing: time.perf_counter, 5 timed runs per cell (median and min reported),
one warm-up, except the two slow scalar cells at 100k: the scalar solver uses 3
runs and the scalar-engine uses a SINGLE pass (it doubles as its latency pass),
so the whole benchmark fits the 60 s budget. The `runs` column always states
the count used. Scalar per-bond latency percentiles come from a separate pass
of min(N, 20,000) calls that times every call.
"""
from __future__ import annotations

import os
import platform
import subprocess
import sys
import tempfile
import time
from datetime import date

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))

from bondengine.batch import (STATUS_OK, dirty_price_from_yield_batch, pack_profiles,  # noqa: E402
                              solve_periodic_rates, yield_from_price_batch)
from bondengine.io import read_bonds  # noqa: E402
from bondengine.pricing import (build_profile, clean_price_from_yield,  # noqa: E402
                                dirty_price_from_profile, solve_periodic_rate,
                                yield_from_dirty_profile)

SETTLEMENT = date(2025, 1, 15)
YIELD_GRID = np.array([-0.005, 0.02, 0.05, 0.10, 0.30, 0.50])
REPEATS = 5
CHUNK = 20000
SIZES_VECTOR = (1_000, 100_000, 1_000_000)
SIZES_SCALAR = (1_000, 100_000)
TIME_BUDGET_S = 60.0


def cpu_name():
    try:
        if platform.system() == "Darwin":
            return subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"],
                                           text=True).strip()
        if platform.system() == "Linux":
            with open("/proc/cpuinfo") as handle:
                for line in handle:
                    if line.startswith("model name"):
                        return line.split(":", 1)[1].strip()
    except Exception:
        pass
    return platform.processor() or platform.machine()


def environment():
    return [("CPU", cpu_name()), ("Logical cores", str(os.cpu_count())),
            ("OS", platform.platform()), ("Python", platform.python_version()),
            ("NumPy", np.__version__)]


def load_universe():
    path = os.path.join(ROOT, "data", "bonds.csv")
    if not os.path.exists(path):
        tmp = tempfile.mkdtemp()
        subprocess.check_call([sys.executable, os.path.join(ROOT, "scripts", "generate_data.py"),
                               "--seed", "42", "--n", "1000", "--out", tmp])
        path = os.path.join(tmp, "bonds.csv")
    bonds, profiles = [], []
    for rec in read_bonds(path):
        if rec.bond is None:
            continue
        try:
            profiles.append(build_profile(rec.bond, SETTLEMENT))
        except ValueError:
            continue                      # matured before settlement
        bonds.append(rec.bond)
    return path, bonds, profiles


LATENCY_CALLS = 20_000
SOLVER_100K_REPEATS = 3


def timed(fn, repeats=REPEATS):
    fn()                                  # warm-up (imports, caches, allocator)
    runs = []
    for _ in range(repeats):
        start = time.perf_counter()
        fn()
        runs.append(time.perf_counter() - start)
    return runs


def latency_pass(call, n, universe_size):
    samples = np.empty(n)
    clock = time.perf_counter
    for i in range(n):
        start = clock()
        call(i % universe_size)
        samples[i] = clock() - start
    return samples * 1e6                  # microseconds


def cell(task, impl, n, runs, lat=None):
    med, best = float(np.median(runs)), float(min(runs))
    row = dict(task=task, impl=impl, n=n, runs=len(runs), median=med, best=best,
               thr_med=n / med, thr_best=n / best, p50=None, p95=None, p99=None)
    if lat is not None:
        row["p50"], row["p95"], row["p99"] = (float(np.percentile(lat, q)) for q in (50, 95, 99))
    return row


def fmt_int(x):
    return "{:,.0f}".format(x)


def table(rows):
    head = ("| implementation | N | runs | median (s) | min (s) | throughput @median (bonds/s) "
            "| throughput @min (bonds/s) | latency p50 / p95 / p99 (µs) |\n"
            "|---|---:|---:|---:|---:|---:|---:|---:|\n")
    body = []
    for r in rows:
        lat = ("%.2f / %.2f / %.2f" % (r["p50"], r["p95"], r["p99"])) if r["p50"] is not None else "-"
        body.append("| %s | %s | %d | %.4f | %.4f | %s | %s | %s |" % (
            r["impl"], fmt_int(r["n"]), r["runs"], r["median"], r["best"],
            fmt_int(r["thr_med"]), fmt_int(r["thr_best"]), lat))
    return head + "\n".join(body) + "\n"


def main():
    t_start = time.perf_counter()
    data_path, bonds, profiles = load_universe()
    pack = pack_profiles(profiles)
    n_bonds, grid = len(bonds), YIELD_GRID
    pidx = np.repeat(np.arange(n_bonds), len(grid))        # problem -> bond
    yields = np.tile(grid, n_bonds)                        # problem -> yield
    U = pidx.size
    lengths_by_problem = pack.lengths[pidx]

    # distinct-problem target prices from the scalar engine (setup, not timed)
    clean_targets = np.array([dirty_price_from_profile(profiles[b], y) - profiles[b].accrued
                              for b, y in zip(pidx, yields)])
    dirty_targets = clean_targets + pack.accrued[pidx]

    def vector_rows(n):
        tiled = np.arange(n) % U
        return tiled[np.argsort(lengths_by_problem[tiled], kind="stable")]

    results = {"price": [], "solve": []}

    # ---- cost of the Python-level step: schedules -> flow profiles -> matrices ----
    def build_all():
        pack_profiles([build_profile(b, SETTLEMENT) for b in bonds])
    build_runs = timed(build_all)
    build_us = float(np.median(build_runs)) / n_bonds * 1e6
    build_us_min = min(build_runs) / n_bonds * 1e6

    # ---- price from yield ----
    for n in SIZES_SCALAR:
        idx = np.arange(n) % U
        pv_calls = [(profiles[pidx[i]], yields[i]) for i in idx[:U]]    # cycle of U problems

        def scalar_pv(n=n):
            for i in range(n):
                p, y = pv_calls[i % U]
                dirty_price_from_profile(p, y)
        lat = latency_pass(lambda i: dirty_price_from_profile(*pv_calls[i]), min(n, LATENCY_CALLS), U)
        results["price"].append(cell("price", "scalar-pv (profile prebuilt)", n,
                                     timed(scalar_pv), lat))

        eng_calls = [(bonds[pidx[i]], yields[i]) for i in range(U)]
        if n <= 1_000:
            def scalar_engine(n=n):
                for i in range(n):
                    b, y = eng_calls[i % U]
                    clean_price_from_yield(b, SETTLEMENT, y)
            lat = latency_pass(lambda i: clean_price_from_yield(eng_calls[i][0], SETTLEMENT,
                                                                eng_calls[i][1]), min(n, LATENCY_CALLS), U)
            results["price"].append(cell("price", "scalar-engine (schedule + PV)", n,
                                         timed(scalar_engine), lat))
        else:   # single pass, which is also the latency pass
            lat = latency_pass(lambda i: clean_price_from_yield(eng_calls[i][0], SETTLEMENT,
                                                                eng_calls[i][1]), n, U)
            results["price"].append(cell("price", "scalar-engine (schedule + PV)", n,
                                         [float(lat.sum() / 1e6)], lat))

    price_checksum = {}
    for n in SIZES_VECTOR:
        rows = vector_rows(n)

        def vector_price(rows=rows, n=n):
            total = 0.0
            for s in range(0, n, CHUNK):
                r = rows[s:s + CHUNK]
                total += float(dirty_price_from_yield_batch(pack.take(pidx[r]), yields[r]).sum())
            price_checksum[n] = total
        results["price"].append(cell("price", "vectorised (NumPy)", n, timed(vector_price)))

    # ---- yield from price ----
    solver_stats = {}
    for n in SIZES_SCALAR:
        solve_calls = [(profiles[pidx[i]], dirty_targets[i]) for i in range(U)]

        def scalar_solve(n=n):
            for i in range(n):
                yield_from_dirty_profile(*solve_calls[i % U])
        lat = latency_pass(lambda i: yield_from_dirty_profile(*solve_calls[i]),
                           min(n, LATENCY_CALLS), U)
        reps = REPEATS if n <= 1_000 else SOLVER_100K_REPEATS
        results["solve"].append(cell("solve", "scalar solver", n, timed(scalar_solve, reps), lat))

    for n in SIZES_VECTOR:
        rows = vector_rows(n)
        agg = {}

        def vector_solve(rows=rows, n=n, agg=agg):
            iters = fallbacks = bad = 0
            for s in range(0, n, CHUNK):
                r = rows[s:s + CHUNK]
                sol = yield_from_price_batch(pack.take(pidx[r]), clean_targets[r])
                iters += int(sol.iterations.sum())
                fallbacks += int(sol.used_bisection.sum())
                bad += int((sol.status != STATUS_OK).sum())
            agg.update(iters=iters, fallbacks=fallbacks, bad=bad)
        results["solve"].append(cell("solve", "vectorised solver", n, timed(vector_solve)))
        solver_stats[n] = dict(agg)

    # ---- solver iteration statistics on the U distinct problems ----
    sc_iters, sc_fb, sc_err = [], 0, 0.0
    for (b, y, tgt) in zip(pidx, yields, dirty_targets):
        sol = yield_from_dirty_profile(profiles[b], tgt)
        sc_iters.append(sol.iterations)
        sc_fb += int(sol.used_bisection)
        sc_err = max(sc_err, abs(sol.ytm - y))
    sc_iters = np.array(sc_iters)

    # stress: start Newton far from the root (r0 = 200% per period) to exercise bisection
    bad_start = 2.0
    st_iters, st_fb = [], 0
    for b, tgt in zip(pidx, dirty_targets):
        res = solve_periodic_rate(profiles[b].times, profiles[b].amounts, tgt,
                                  initial_rate=bad_start)
        st_iters.append(res.iterations)
        st_fb += int(res.used_bisection)
    st_iters = np.array(st_iters)
    full = pack.take(pidx)
    vb_rate, vb_iters, vb_used, vb_status = solve_periodic_rates(
        full.times, full.amounts, dirty_targets, initial_rate=np.full(U, bad_start))

    # ---- equivalence: batch vs scalar on all U problems ----
    batch_dirty = dirty_price_from_yield_batch(full, yields)
    scalar_dirty = np.array([dirty_price_from_profile(profiles[b], y) for b, y in zip(pidx, yields)])
    price_diff = float(np.abs(batch_dirty - scalar_dirty).max())
    sol = yield_from_price_batch(full, clean_targets)
    scalar_yields = np.array([yield_from_dirty_profile(profiles[b], t).ytm
                              for b, t in zip(pidx, dirty_targets)])
    yield_diff = float(np.abs(sol.ytm - scalar_yields).max())
    roundtrip = float(np.abs(sol.ytm - yields).max())

    elapsed = time.perf_counter() - t_start

    # ------------------------------------------------------------------ report
    def find(group, impl, n):
        return next(r for r in results[group] if r["impl"].startswith(impl) and r["n"] == n)

    speed_lines = []
    for n in SIZES_SCALAR:
        v = find("price", "vectorised", n)
        speed_lines.append("| price | %s | vectorised vs scalar-pv | %.1fx |" % (
            fmt_int(n), find("price", "scalar-pv", n)["median"] / v["median"]))
        speed_lines.append("| price | %s | vectorised vs scalar-engine | %.1fx |" % (
            fmt_int(n), find("price", "scalar-engine", n)["median"] / v["median"]))
        speed_lines.append("| solve | %s | vectorised vs scalar solver | %.1fx |" % (
            fmt_int(n), find("solve", "scalar solver", n)["median"]
            / find("solve", "vectorised", n)["median"]))

    md = []
    md.append("# Benchmark results\n")
    md.append("_Generated by `benchmarks/bench.py`; every number below was measured by that run._\n")
    md.append("## Environment\n")
    md.append("\n".join("- **%s:** %s" % kv for kv in environment()) + "\n")
    md.append("## Workload and method\n")
    md.append("- Universe: `%s` -> %d priceable bonds x %d yields (%s) = **%s distinct problems**, "
              "settlement %s. Runs of N bonds cycle through these problems."
              % (os.path.relpath(data_path, ROOT) if data_path.startswith(ROOT) else "generated seed-42 sample",
                 n_bonds, len(grid), ", ".join("%.1f%%" % (g * 100) for g in grid), fmt_int(U), SETTLEMENT))
    md.append("- Flow matrices are padded to the longest bond in a chunk; mean flows per bond %.1f, longest %d."
              % (pack.lengths.mean(), pack.lengths.max()))
    md.append("- %d timed runs per cell after one warm-up, except the scalar solver at N = 100,000 (%d runs) "
              "and the scalar-engine at N = 100,000 (1 run); see the `runs` column. `time.perf_counter`; "
              "median and min reported." % (REPEATS, SOLVER_100K_REPEATS))
    md.append("- Vectorised timings include gathering each %s-row chunk's matrices; chunk rows are sorted by "
              "flow count to limit padding." % fmt_int(CHUNK))
    md.append("- The scalar-engine run at N = 100,000 is a single pass (more would exceed the 60 s budget); "
              "its throughput comes from that pass, which also provides its latency percentiles.")
    md.append("- Latency percentiles: one separate pass of min(N, %s) scalar calls, each timed individually."
              % fmt_int(LATENCY_CALLS))
    md.append("- Speedups exist only where a scalar run was measured (1,000 and 100,000); none is "
              "extrapolated to 1,000,000.\n")
    md.append("## Python-level cost (schedule -> profile -> padded matrix)\n")
    md.append("Building flow matrices for the %d distinct bonds: **%.1f µs/bond at the median, %.1f µs/bond at "
              "the min** (%d runs). This step is not parallel or vectorised; it is excluded from the "
              "'vectorised' rows above and is the bottleneck for distinct-bond workloads.\n"
              % (n_bonds, build_us, build_us_min, REPEATS))
    md.append("## Price from yield\n")
    md.append(table(results["price"]))
    md.append("## Yield from price (Newton + bisection fallback)\n")
    md.append(table(results["solve"]))
    md.append("## Speedup (median run time ratio)\n")
    md.append("| task | N | comparison | speedup |\n|---|---:|---|---:|\n" + "\n".join(speed_lines) + "\n")
    md.append("## Solver iterations\n")
    md.append("| scenario | problems | mean iterations | max iterations | bisection fallbacks |\n"
              "|---|---:|---:|---:|---:|")
    md.append("| scalar, default start | %s | %.3f | %d | %d |" % (fmt_int(U), sc_iters.mean(),
                                                                  sc_iters.max(), sc_fb))
    for n in SIZES_VECTOR:
        s = solver_stats[n]
        md.append("| vectorised, default start, N=%s | %s | %.3f | - | %d |" % (
            fmt_int(n), fmt_int(n), s["iters"] / n, s["fallbacks"]))
    md.append("| scalar, stress start r0=%.0f%% per period | %s | %.3f | %d | %d |" % (
        bad_start * 100, fmt_int(U), st_iters.mean(), st_iters.max(), st_fb))
    md.append("| vectorised, stress start r0=%.0f%% per period | %s | %.3f | %d | %d |\n" % (
        bad_start * 100, fmt_int(U), vb_iters.mean(), vb_iters.max(), int(vb_used.sum())))
    md.append("Iterations count Newton evaluations plus bisection steps. The stress rows start Newton "
              "on the wrong side of the root to exercise the fallback path; the default rows use the "
              "engine's own starting guess.\n")
    md.append("## Equivalence and accuracy (all %s problems)\n" % fmt_int(U))
    md.append("- max |batch - scalar| dirty price: **%.3e**" % price_diff)
    md.append("- max |batch - scalar| solved yield: **%.3e**" % yield_diff)
    md.append("- max |solved yield - input yield| (scalar solver): **%.3e**; (batch): **%.3e**\n"
              % (sc_err, roundtrip))
    md.append("Total benchmark wall time: **%.1f s** (budget %.0f s).\n" % (elapsed, TIME_BUDGET_S))

    text = "\n".join(md)
    out_path = os.path.join(ROOT, "benchmarks", "results.md")
    with open(out_path, "w", encoding="utf-8") as handle:
        handle.write(text)
    print(text)
    print("written to %s" % out_path)

    ok = price_diff < 1e-9 and yield_diff < 1e-9 and all(
        solver_stats[n]["bad"] == 0 for n in SIZES_VECTOR)
    if not ok:
        print("FAIL: batch/scalar mismatch or unsolved rows", file=sys.stderr)
        return 1
    if elapsed > TIME_BUDGET_S:   # informational: a slow machine must not fail the pipeline
        print("WARNING: benchmark took %.1f s, over the %.0f s budget" % (elapsed, TIME_BUDGET_S),
              file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
