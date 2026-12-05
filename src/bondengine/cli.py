"""Command line interface:  python -m bondengine run ...

    python -m bondengine run --bonds bonds.csv --curve curve.csv \\
        --settlement 2025-01-15 --out results.csv

One output row is written per input row (order preserved). A bad row never
stops the run; it gets status "error" and a reason.

Row status:
  ok       full analytics (and curve_price / z_spread when a usable curve was given)
  partial  yield analytics are fine but the curve step failed for this row;
           curve_price / z_spread are blank and `error` says why
  error    the row was rejected or could not be priced

A missing, unreadable or invalid curve file never stops price-from-yield work:
the curve columns stay blank and the summary (and stderr) say why.

Exit code is 0 when the run completes, 2 for problems with the bonds file or
the arguments.
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from collections import OrderedDict
from datetime import date
from typing import List, Optional, Sequence, Tuple

from .curve import ZeroCurve, price_from_curve, z_spread_from_price
from .io import (BondRecord, InputFileError, ResultRow, parse_date, read_bonds,
                 read_curve, write_results)
from .pricing import build_profile, price_bond


def _settlement_arg(text: str) -> date:
    try:
        return parse_date(text, "settlement")
    except ValueError as exc:
        raise argparse.ArgumentTypeError(str(exc))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="bondengine",
                                     description="Deterministic bond pricing engine")
    sub = parser.add_subparsers(dest="command")
    sub.required = True
    run = sub.add_parser("run", help="price every bond in a term-sheet CSV")
    run.add_argument("--bonds", required=True, help="bonds CSV (see README)")
    run.add_argument("--curve", help="zero curve CSV: tenor_years, zero_rate (optional)")
    run.add_argument("--settlement", required=True, type=_settlement_arg,
                     help="settlement date YYYY-MM-DD")
    run.add_argument("--out", required=True, help="results CSV to write")
    return parser


def load_curve(path: Optional[str]) -> Tuple[Optional[ZeroCurve], str, Optional[str]]:
    """(curve or None, summary note, warning or None). Never raises."""
    if not path:
        return None, "Curve: none supplied; curve_price and z_spread left blank", None
    try:
        data = read_curve(path)
        curve = ZeroCurve.from_pillars(data.pillars)
    except (InputFileError, ValueError) as exc:
        reason = str(exc)
        return (None, "Curve unusable (%s); curve_price and z_spread left blank" % reason,
                "curve file ignored: %s" % reason)
    note = "Curve: %d pillars loaded, %d rows rejected" % (len(data.pillars), len(data.rejected))
    warning = None
    if data.rejected:
        line, why = data.rejected[0]
        warning = "%d curve row(s) rejected, e.g. line %d: %s" % (len(data.rejected), line, why)
    return curve, note, warning


def price_record(record: BondRecord, settlement: date,
                 curve: Optional[ZeroCurve] = None) -> ResultRow:
    """Price one parsed row; every failure becomes an error row, never a crash."""
    if record.error is not None or record.bond is None:
        return ResultRow(record.id, "error",
                         "line %d: rejected: %s" % (record.line, record.error))
    try:
        profile = build_profile(record.bond, settlement)
        r = price_bond(record.bond, settlement, ytm=record.ytm,
                       clean_price=record.clean_price, profile=profile)
    except ValueError as exc:
        return ResultRow(record.id, "error", "line %d: pricing failed: %s" % (record.line, exc))
    except Exception as exc:  # defensive: the engine must never take the batch down
        return ResultRow(record.id, "error", "line %d: internal error (%s): %s"
                         % (record.line, type(exc).__name__, exc))
    base = dict(clean=r.clean, dirty=r.dirty, accrued=r.accrued, ytm=r.ytm,
                macaulay_duration=r.macaulay_duration, mod_duration=r.modified_duration,
                convexity=r.convexity, dv01=r.dv01)
    if curve is None:
        return ResultRow(record.id, "ok", "", **base)
    try:
        curve_price = price_from_curve(record.bond, curve, settlement, profile=profile)
        z_spread = z_spread_from_price(record.bond, curve, settlement, r.clean,
                                       profile=profile).z_spread
    except Exception as exc:  # e.g. price outside what any z-spread can match
        return ResultRow(record.id, "partial", "line %d: curve analytics failed: %s"
                         % (record.line, exc), **base)
    return ResultRow(record.id, "ok", "", curve_price=curve_price, z_spread=z_spread, **base)


def price_records(records: Sequence[BondRecord], settlement: date,
                  curve: Optional[ZeroCurve] = None) -> List[ResultRow]:
    return [price_record(rec, settlement, curve) for rec in records]


def _reason_counts(records: Sequence[BondRecord], results: Sequence[ResultRow]):
    """(rejected_at_input, failed_at_pricing, curve_failures) as {reason: [lines]}."""
    rejected: "OrderedDict[str, List[int]]" = OrderedDict()
    failed: "OrderedDict[str, List[int]]" = OrderedDict()
    partial: "OrderedDict[str, List[int]]" = OrderedDict()
    for rec, res in zip(records, results):
        if res.status == "ok":
            continue
        if rec.error is not None:
            rejected.setdefault(rec.error, []).append(rec.line)
            continue
        reason = res.error.split(": ", 1)[1]          # drop the "line N: " prefix
        (partial if res.status == "partial" else failed).setdefault(reason, []).append(rec.line)
    return rejected, failed, partial


def _format_group(title: str, groups, limit: int = 10) -> List[str]:
    total = sum(len(v) for v in groups.values())
    if not total:
        return []
    lines = ["%s: %d" % (title, total)]
    for reason, rows in list(groups.items())[:limit]:
        shown = ", ".join(str(n) for n in rows[:3]) + (", ..." if len(rows) > 3 else "")
        lines.append("  %5d x %s  (line %s)" % (len(rows), reason, shown))
    if len(groups) > limit:
        lines.append("  ... and %d more distinct reasons" % (len(groups) - limit))
    return lines


def summarize(records: Sequence[BondRecord], results: Sequence[ResultRow],
              elapsed: float, curve_note: Optional[str], out_path: str) -> str:
    priced = sum(1 for r in results if r.status in ("ok", "partial"))
    with_curve = sum(1 for r in results if r.curve_price is not None)
    rejected, failed, partial = _reason_counts(records, results)
    lines = ["Rows read: %d" % len(records),
             "Rows priced: %d" % priced]
    lines += _format_group("Rows rejected (invalid input)", rejected)
    lines += _format_group("Rows failed (pricing error)", failed)
    lines += _format_group("Rows priced without curve analytics", partial)
    if curve_note:
        lines.append(curve_note)
        lines.append("Rows with curve_price and z_spread: %d" % with_curve)
    rate = len(records) / elapsed if elapsed > 0 else float("inf")
    lines.append("Time taken: %.3f s (%.0f rows/s)" % (elapsed, rate))
    lines.append("Results written to %s" % out_path)
    return "\n".join(lines)


def run(args: argparse.Namespace) -> int:
    start = time.perf_counter()
    records = read_bonds(args.bonds)
    curve, curve_note, curve_warning = load_curve(args.curve)
    if curve_warning:
        print("warning: %s" % curve_warning, file=sys.stderr)
    results = price_records(records, args.settlement, curve)
    out_dir = os.path.dirname(os.path.abspath(args.out))
    os.makedirs(out_dir, exist_ok=True)
    write_results(args.out, results)
    elapsed = time.perf_counter() - start
    print(summarize(records, results, elapsed, curve_note, args.out))
    return 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return run(args)
    except InputFileError as exc:
        print("error: %s" % exc, file=sys.stderr)
        return 2
    except OSError as exc:
        print("error: %s" % exc, file=sys.stderr)
        return 2
