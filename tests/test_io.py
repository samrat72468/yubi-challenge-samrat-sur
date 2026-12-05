from __future__ import annotations

import csv
from datetime import date

import pytest

from bondengine.io import (
    InputFileError, OUTPUT_COLUMNS, ResultRow, read_bonds, read_curve, write_results,
)

HEADER = "id,issue_date,maturity_date,coupon_rate,face,frequency,day_count,bdc,eom,yield,clean_price"
GOOD = "B1,2024-06-15,2034-06-15,0.06,100,2,ACT/ACT_ICMA,UNADJUSTED,false,0.08,"


def write(tmp_path, text, name="bonds.csv", encoding="utf-8"):
    path = tmp_path / name
    path.write_bytes(text.encode(encoding))
    return str(path)


def one(tmp_path, row, header=HEADER):
    return read_bonds(write(tmp_path, header + "\n" + row + "\n"))[0]


def test_valid_row_parsed(tmp_path):
    rec = one(tmp_path, GOOD)
    assert rec.error is None and rec.id == "B1" and rec.line == 2
    assert rec.bond.coupon_rate == 0.06 and rec.bond.frequency == 2
    assert rec.ytm == 0.08 and rec.clean_price is None


def test_price_row_parsed(tmp_path):
    rec = one(tmp_path, "B2,2024-06-15,2034-06-15,0.06,100,2,30/360,,,,97.25")
    assert rec.error is None and rec.clean_price == 97.25 and rec.ytm is None
    assert rec.bond.eom is False  # blank bdc/eom -> defaults


@pytest.mark.parametrize("row, fragment", [
    ("B,2024-13-45,2034-06-15,0.06,100,2,30/360,,,0.05,", "not a real calendar date"),
    ("B,2024/06/15,2034-06-15,0.06,100,2,30/360,,,0.05,", "YYYY-MM-DD"),
    ("B,20240615,2034-06-15,0.06,100,2,30/360,,,0.05,", "YYYY-MM-DD"),
    ("B,2024-06-15,2024-06-15,0.06,100,2,30/360,,,0.05,", "after issue_date"),
    ("B,2024-06-15,2034-06-15,abc,100,2,30/360,,,0.05,", "coupon_rate must be a number"),
    ("B,2024-06-15,2034-06-15,nan,100,2,30/360,,,0.05,", "coupon_rate must be a number"),
    ("B,2024-06-15,2034-06-15,1e999,100,2,30/360,,,0.05,", "finite"),
    ("B,2024-06-15,2034-06-15,-0.01,100,2,30/360,,,0.05,", "coupon_rate"),
    ("B,2024-06-15,2034-06-15,0.06,0,2,30/360,,,0.05,", "face"),
    ("B,2024-06-15,2034-06-15,0.06,-5,2,30/360,,,0.05,", "face"),
    ("B,2024-06-15,2034-06-15,0.06,100,3,30/360,,,0.05,", "frequency"),
    ("B,2024-06-15,2034-06-15,0.06,100,2.5,30/360,,,0.05,", "whole number"),
    ("B,2024-06-15,2034-06-15,0.06,100,2,ACT/999,,,0.05,", "unknown day count"),
    ("B,2024-06-15,2034-06-15,0.06,100,2,30/360,sideways,,0.05,", "business day convention"),
    ("B,2024-06-15,2034-06-15,0.06,100,2,30/360,,maybe,0.05,", "eom"),
    ("B,2024-06-15,2034-06-15,0.06,100,2,30/360,,,0.05,98", "not both"),
    ("B,2024-06-15,2034-06-15,0.06,100,2,30/360,,,,", "yield or clean_price is required"),
    ("B,2024-06-15,2034-06-15,0.06,100,2,30/360,,,five,", "yield must be a number"),
    (",2024-06-15,2034-06-15,0.06,100,2,30/360,,,0.05,", "id is required"),
    ("B,2024-06-15,2034-06-15,0.06,100", "frequency is required"),
    ("B,2024-06-15,2034-06-15,0.06,100,2,30/360,,,0.05,,extra,cells", "fields"),
])
def test_bad_rows_are_reported_with_reason(tmp_path, row, fragment):
    rec = one(tmp_path, row)
    assert rec.bond is None and fragment in rec.error


def test_bad_rows_do_not_stop_other_rows(tmp_path):
    text = "\n".join([HEADER, GOOD, "garbage,row", GOOD.replace("B1", "B3")]) + "\n"
    recs = read_bonds(write(tmp_path, text))
    assert [r.error is None for r in recs] == [True, False, True]
    assert [r.line for r in recs] == [2, 3, 4]


def test_header_case_order_whitespace_bom_extra_columns_blank_lines(tmp_path):
    text = ("﻿ Clean_Price , ID,Day_Count,Frequency,Face,Coupon_Rate,Maturity_Date,"
            "Issue_Date,Notes\n"
            "\n"
            "99.5, \"X,1\" ,ACT/365F,4, 1000 ,0.05,2030-01-31,2024-01-31,hello\n"
            ",,,,,,,,\n")
    recs = read_bonds(write(tmp_path, text))
    assert len(recs) == 1 and recs[0].error is None
    assert recs[0].id == "X,1" and recs[0].clean_price == 99.5
    assert recs[0].bond.face == 1000.0 and recs[0].bond.issue_date == date(2024, 1, 31)


def test_crlf_line_endings(tmp_path):
    recs = read_bonds(write(tmp_path, HEADER + "\r\n" + GOOD + "\r\n"))
    assert len(recs) == 1 and recs[0].error is None


def test_header_only_file_gives_no_records(tmp_path):
    assert read_bonds(write(tmp_path, HEADER + "\n")) == []


@pytest.mark.parametrize("text, fragment", [
    ("", "empty"),
    ("id,issue_date\nB,2024-01-01\n", "missing required column"),
    (HEADER.replace("yield,clean_price", "foo,bar") + "\n", "'yield' or a 'clean_price'"),
    ("id,id,issue_date,maturity_date,coupon_rate,face,frequency,day_count,yield\n", "duplicate"),
])
def test_file_level_errors(tmp_path, text, fragment):
    with pytest.raises(InputFileError, match=fragment):
        read_bonds(write(tmp_path, text))


def test_missing_file_and_bad_encoding(tmp_path):
    with pytest.raises(InputFileError, match="cannot read"):
        read_bonds(str(tmp_path / "nope.csv"))
    with pytest.raises(InputFileError, match="UTF-8"):
        read_bonds(write(tmp_path, "id\xe9,x\n", encoding="latin-1"))


def test_curve_reading_reports_bad_rows(tmp_path):
    path = write(tmp_path, "tenor_years,zero_rate\n1,0.03\n0,0.02\nabc,0.04\n5,-0.001\n", "c.csv")
    curve = read_curve(path)
    assert curve.pillars == ((1.0, 0.03), (5.0, -0.001))
    assert [line for line, _ in curve.rejected] == [3, 4]
    with pytest.raises(InputFileError, match="tenor_years"):
        read_curve(write(tmp_path, "a,b\n1,2\n", "bad.csv"))


def test_write_results_columns_and_exact_floats(tmp_path):
    path = str(tmp_path / "out.csv")
    write_results(path, [ResultRow("A", clean=0.1 + 0.2, dirty=1.0),
                         ResultRow("B", "error", "line 3: nope")])
    rows = list(csv.reader(open(path)))
    assert tuple(rows[0]) == OUTPUT_COLUMNS
    assert rows[1][:3] == ["A", "0.30000000000000004", "1.0"] and rows[1][-2:] == ["ok", ""]
    assert rows[2][0] == "B" and rows[2][1] == "" and rows[2][-2:] == ["error", "line 3: nope"]
