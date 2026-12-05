"""CSV input/output with row-level validation.

Reading never crashes on a bad ROW: each bad row is kept as a record that
carries a human-readable reason, so one typo cannot sink a 100,000-row file.
Only FILE-level problems (unreadable file, missing required column) raise
`InputFileError`.

Bonds CSV (header names are case-insensitive, column order is free, extra
columns are ignored):
    required  id, issue_date, maturity_date, coupon_rate, face, frequency, day_count
    optional  bdc (default UNADJUSTED), eom (default false)
    price     yield (decimal) OR clean_price (per 100) - exactly one per row
Dates are strict ISO YYYY-MM-DD. Rates are decimals (0.05 = 5%).

Curve CSV: tenor_years, zero_rate.
"""
from __future__ import annotations

import csv
import math
import re
from dataclasses import dataclass
from datetime import date
from typing import Dict, List, Optional, Sequence, Tuple

from .bond import FixedRateBond

BOND_REQUIRED = ("id", "issue_date", "maturity_date", "coupon_rate", "face",
                 "frequency", "day_count")
CURVE_REQUIRED = ("tenor_years", "zero_rate")
OUTPUT_COLUMNS = ("id", "clean", "dirty", "accrued", "ytm", "macaulay_duration",
                  "mod_duration", "convexity", "dv01", "curve_price", "z_spread",
                  "status", "error")

_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_NUM_RE = re.compile(r"^[+-]?(\d+(\.\d*)?|\.\d+)([eE][+-]?\d+)?$")
_TRUE = {"true", "1", "yes", "y", "t"}
_FALSE = {"false", "0", "no", "n", "f", ""}


class InputFileError(ValueError):
    """The whole file is unusable (not just one row)."""


# --------------------------------------------------------------------------
# Field parsers (each raises ValueError naming the field)
# --------------------------------------------------------------------------

def parse_date(text: str, field: str) -> date:
    # Strict regex: Python 3.11's date.fromisoformat is looser than 3.9's.
    if not _DATE_RE.match(text):
        raise ValueError("%s must be a date as YYYY-MM-DD; got %r" % (field, text))
    try:
        return date(int(text[0:4]), int(text[5:7]), int(text[8:10]))
    except ValueError:
        raise ValueError("%s is not a real calendar date: %r" % (field, text))


def parse_float(text: str, field: str) -> float:
    if not _NUM_RE.match(text):
        raise ValueError("%s must be a number; got %r" % (field, text))
    value = float(text)
    if not math.isfinite(value):
        raise ValueError("%s must be finite; got %r" % (field, text))
    return value


def parse_int(text: str, field: str) -> int:
    value = parse_float(text, field)
    if value != int(value):
        raise ValueError("%s must be a whole number; got %r" % (field, text))
    return int(value)


def parse_bool(text: str, field: str) -> bool:
    key = text.strip().lower()
    if key in _TRUE:
        return True
    if key in _FALSE:
        return False
    raise ValueError("%s must be true or false; got %r" % (field, text))


# --------------------------------------------------------------------------
# Reading
# --------------------------------------------------------------------------

@dataclass(frozen=True)
class BondRecord:
    """One data row of the bonds CSV: either a valid bond or a rejection."""
    line: int
    id: str
    bond: Optional[FixedRateBond] = None
    ytm: Optional[float] = None
    clean_price: Optional[float] = None
    error: Optional[str] = None


def _read_table(path: str, required: Sequence[str]):
    """Read a CSV file into (column index by lower-cased header, data rows).

    Each data row is (physical line number, cells); blank rows are dropped.
    Raises InputFileError for file-level problems.
    """
    try:
        with open(path, newline="", encoding="utf-8-sig") as handle:
            reader = csv.reader(handle, skipinitialspace=True)
            header = None
            rows: List[Tuple[int, List[str]]] = []
            for cells in reader:
                if not any(c.strip() for c in cells):
                    continue                      # blank line / row of commas
                if header is None:
                    header = [c.strip().lower() for c in cells]
                    continue
                rows.append((reader.line_num, cells))
    except OSError as exc:
        raise InputFileError("cannot read %s: %s" % (path, exc.strerror or exc))
    except UnicodeDecodeError:
        raise InputFileError("%s is not valid UTF-8 text" % path)
    except csv.Error as exc:
        raise InputFileError("%s is not valid CSV: %s" % (path, exc))
    if header is None:
        raise InputFileError("%s is empty (no header row)" % path)
    if len(set(header)) != len(header):
        raise InputFileError("%s has duplicate column names in its header" % path)
    missing = [c for c in required if c not in header]
    if missing:
        raise InputFileError("%s is missing required column(s): %s (found: %s)"
                             % (path, ", ".join(missing), ", ".join(header)))
    return {name: i for i, name in enumerate(header)}, rows


def _cell(cells: Sequence[str], columns: Dict[str, int], name: str) -> str:
    i = columns.get(name)
    if i is None or i >= len(cells):
        return ""
    return cells[i].strip()


def _parse_bond_row(columns: Dict[str, int], line: int, cells: List[str]) -> BondRecord:
    bond_id = _cell(cells, columns, "id")
    if len(cells) > len(columns):
        return BondRecord(line, bond_id, error="row has %d fields but the header has %d"
                          % (len(cells), len(columns)))
    try:
        if not bond_id:
            raise ValueError("id is required")
        get = lambda name: _cell(cells, columns, name)  # noqa: E731
        for name in ("issue_date", "maturity_date", "coupon_rate", "face",
                     "frequency", "day_count"):
            if not get(name):
                raise ValueError("%s is required" % name)
        issue = parse_date(get("issue_date"), "issue_date")
        maturity = parse_date(get("maturity_date"), "maturity_date")
        coupon = parse_float(get("coupon_rate"), "coupon_rate")
        face = parse_float(get("face"), "face")
        frequency = parse_int(get("frequency"), "frequency")
        eom = parse_bool(get("eom"), "eom")
        try:
            bond = FixedRateBond(bond_id, issue, maturity, coupon, face, frequency,
                                 get("day_count"), get("bdc") or "UNADJUSTED", eom)
        except ValueError as exc:
            raise ValueError("invalid term sheet: %s" % exc)
        y_text, p_text = get("yield"), get("clean_price")
        if y_text and p_text:
            raise ValueError("give either yield or clean_price, not both")
        if not y_text and not p_text:
            raise ValueError("one of yield or clean_price is required")
        ytm = parse_float(y_text, "yield") if y_text else None
        price = parse_float(p_text, "clean_price") if p_text else None
    except ValueError as exc:
        return BondRecord(line, bond_id, error=str(exc))
    return BondRecord(line, bond_id, bond, ytm, price)


def read_bonds(path: str) -> List[BondRecord]:
    """Read a bonds CSV into one record per data row (file order preserved)."""
    columns, rows = _read_table(path, BOND_REQUIRED)
    if "yield" not in columns and "clean_price" not in columns:
        raise InputFileError("%s needs a 'yield' or a 'clean_price' column" % path)
    return [_parse_bond_row(columns, line, cells) for line, cells in rows]


@dataclass(frozen=True)
class CurveData:
    pillars: Tuple[Tuple[float, float], ...]       # (tenor_years, zero_rate), file order
    rejected: Tuple[Tuple[int, str], ...]          # (line, reason)


def read_curve(path: str) -> CurveData:
    """Read curve pillars; unparsable rows are reported, not fatal."""
    columns, rows = _read_table(path, CURVE_REQUIRED)
    pillars: List[Tuple[float, float]] = []
    rejected: List[Tuple[int, str]] = []
    for line, cells in rows:
        try:
            tenor = parse_float(_cell(cells, columns, "tenor_years"), "tenor_years")
            rate = parse_float(_cell(cells, columns, "zero_rate"), "zero_rate")
            if tenor <= 0:
                raise ValueError("tenor_years must be > 0; got %r" % tenor)
        except ValueError as exc:
            rejected.append((line, str(exc)))
            continue
        pillars.append((tenor, rate))
    return CurveData(tuple(pillars), tuple(rejected))


# --------------------------------------------------------------------------
# Writing
# --------------------------------------------------------------------------

@dataclass(frozen=True)
class ResultRow:
    id: str
    status: str = "ok"
    error: str = ""
    clean: Optional[float] = None
    dirty: Optional[float] = None
    accrued: Optional[float] = None
    ytm: Optional[float] = None
    macaulay_duration: Optional[float] = None
    mod_duration: Optional[float] = None
    convexity: Optional[float] = None
    dv01: Optional[float] = None
    curve_price: Optional[float] = None
    z_spread: Optional[float] = None


def write_results(path: str, rows: Sequence[ResultRow]) -> None:
    """Write results; floats use repr() so output is exact and deterministic."""
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(OUTPUT_COLUMNS)
        for row in rows:
            writer.writerow(["" if getattr(row, c) is None else getattr(row, c)
                             for c in OUTPUT_COLUMNS])
