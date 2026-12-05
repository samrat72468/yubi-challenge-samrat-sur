"""Command line interface:  python -m bondengine run ...

    python -m bondengine run --bonds bonds.csv --curve curve.csv \\
        --settlement 2025-01-15 --out results.csv

One output row is written per input row (order preserved). A bad row never
stops the run; it gets status "error" and a reason. Exit code is 0 when the
run completes, 2 for file-level problems (unreadable/malformed file, bad
arguments).
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from collections import OrderedDict
from datetime import date
from typing import List, Optional, Sequence, Tuple

from .io import (BondRecord, InputFileError, ResultRow, parse_date, read_bonds,
                 read_curve, write_results)
from .pricing import price_bond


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
    run.add_argument("--curve", help="zero curve CSV: tenor_years, zero_rate")
    run.add_argument("--settlement", required=True, type=_settlement_arg,
                     help="settlement date YYYY-MM-DD")
    run.add_argument("--out", required=True, help="results CSV to write")
    return parser


def price_record(record: BondRecord, settlement: date) -> ResultRow:
    """Price one parsed row; every failure becomes an error row, never a crash."""
    if record.error is not None or record.bond is None:
        return ResultRow(record.id, "error",
                         "line %d: rejected: %s" % (record.line, record.error))
    try:
        r = price_bond(record.bond, settlement, ytm=record.ytm,
                       clean_price=record.clean_price)
    except ValueError as exc:
        return ResultRow(record.id, "error", "line %d: pricing failed: %s" % (record.line, exc))
    except Exception as exc:  # defensive: the engine must never take the batch down
        return ResultRow(record.id, "error", "line %d: internal error (%s): %s"
                         % (record.line, type(exc).__name__, exc))
    return ResultRow(record.id, "ok", "", r.clean, r.dirty, r.accrued, r.ytm,
                     r.macaulay_duration, r.modified_duration, r.convexity, r.dv01)


def price_records(records: Sequence[BondRecord], settlement: date) -> List[ResultRow]:
    return [price_record(rec, settlement) for rec in records]


def _reason_counts(records: Sequence[BondRecord], results: Sequence[ResultRow]):
    """(rejected_at_input, failed_at_pricing) as ordered {reason: [lines]}."""
    rejected: "OrderedDict[str, List[int]]" = OrderedDict()
    failed: "OrderedDict[str, List[int]]" = OrderedDict()
    for rec, res in zip(records, results):
        if res.status == "ok":
            continue
        if rec.error is not None:
            rejected.setdefault(rec.error, []).append(rec.line)
        else:
            reason = res.error.split(": ", 1)[1]      # drop the "line N: " prefix
            failed.setdefault(reason, []).append(rec.line)
    return rejected, failed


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
    priced = sum(1 for r in results if r.status == "ok")
    rejected, failed = _reason_counts(records, results)
    lines = ["Rows read: %d" % len(records),
             "Rows priced: %d" % priced]
    lines += _format_group("Rows rejected (invalid input)", rejected)
    lines += _format_group("Rows failed (pricing error)", failed)
    if curve_note:
        lines.append(curve_note)
    rate = len(records) / elapsed if elapsed > 0 else float("inf")
    lines.append("Time taken: %.3f s (%.0f rows/s)" % (elapsed, rate))
    lines.append("Results written to %s" % out_path)
    return "\n".join(lines)


def run(args: argparse.Namespace) -> int:
    start = time.perf_counter()
    records = read_bonds(args.bonds)
    curve_note = None
    if args.curve:
        curve = read_curve(args.curve)
        curve_note = "Curve: %d pillars loaded, %d rows rejected" % (
            len(curve.pillars), len(curve.rejected))
    results = price_records(records, args.settlement)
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
