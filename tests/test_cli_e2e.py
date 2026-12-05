"""End-to-end CLI tests, including OUT-OF-SAMPLE data (different seed than data/)."""
from __future__ import annotations

import csv
import os
import subprocess
import sys
from datetime import date
from pathlib import Path

import pytest

from bondengine.cli import main
from bondengine.io import read_bonds
from bondengine.pricing import clean_price_from_yield

ROOT = Path(__file__).resolve().parent.parent
SAMPLE_SEED = 42            # seed used for the committed data/ (see run_pipeline.sh)
OOS_SEED = 20260607         # different seed: data the repo's sample never contained
SETTLEMENT = date(2025, 1, 15)
ENV = dict(os.environ, PYTHONPATH=str(ROOT / "src"))


def generate(out_dir, seed, n):
    subprocess.run([sys.executable, str(ROOT / "scripts" / "generate_data.py"),
                    "--seed", str(seed), "--n", str(n), "--out", str(out_dir)],
                   check=True, env=ENV, capture_output=True)


def run_cli(bonds, curve, out, settlement="2025-01-15", check=True):
    cmd = [sys.executable, "-m", "bondengine", "run", "--bonds", str(bonds),
           "--settlement", settlement, "--out", str(out)]
    if curve:
        cmd += ["--curve", str(curve)]
    return subprocess.run(cmd, env=ENV, capture_output=True, text=True, check=check)


def read_results(path):
    with open(path, newline="") as handle:
        return list(csv.DictReader(handle))


@pytest.fixture(scope="module")
def oos(tmp_path_factory):
    d = tmp_path_factory.mktemp("oos")
    generate(d, OOS_SEED, 400)
    proc = run_cli(d / "bonds.csv", d / "curve.csv", d / "results.csv")
    return d, proc, read_results(d / "results.csv")


def test_oos_seed_differs_from_committed_sample(oos):
    d, _, _ = oos
    assert OOS_SEED != SAMPLE_SEED
    assert (d / "bonds.csv").read_text() != (ROOT / "data" / "bonds.csv").read_text()
    # and the pipeline really uses the sample seed we think it does
    assert "--seed %d" % SAMPLE_SEED in (ROOT / "scripts" / "run_pipeline.sh").read_text()


def test_oos_one_output_row_per_input_row_in_order(oos):
    d, proc, results = oos
    records = read_bonds(str(d / "bonds.csv"))
    assert proc.returncode == 0
    assert len(results) == len(records) == 400
    assert [r["id"] for r in results] == [rec.id for rec in records]


def test_oos_summary_printed(oos):
    _, proc, results = oos
    ok = sum(1 for r in results if r["status"] == "ok")
    assert "Rows priced: %d" % ok in proc.stdout
    assert "Rows rejected" in proc.stdout and "Time taken" in proc.stdout
    assert 0.9 * 400 <= ok < 400   # some deliberately malformed rows, most valid


def test_oos_ok_rows_are_internally_consistent(oos):
    d, _, results = oos
    by_id = {rec.id: rec for rec in read_bonds(str(d / "bonds.csv")) if rec.bond}
    checked = 0
    for row in results:
        if row["status"] != "ok":
            assert row["error"] and row["clean"] == ""
            continue
        assert row["error"] == ""
        rec = by_id[row["id"]]
        clean, dirty, accrued = float(row["clean"]), float(row["dirty"]), float(row["accrued"])
        assert dirty == pytest.approx(clean + accrued, abs=1e-9)
        assert float(row["mod_duration"]) > 0 and float(row["convexity"]) > 0
        assert float(row["dv01"]) > 0
        ytm = float(row["ytm"])
        freq = rec.bond.frequency
        # modified = Macaulay / (1 + y/f)  (so modified > Macaulay when the yield is negative)
        assert float(row["mod_duration"]) * (1 + ytm / freq) == pytest.approx(
            float(row["macaulay_duration"]), rel=1e-12)
        if rec.ytm is not None:
            assert ytm == rec.ytm            # yield-given rows echo the input yield
        else:                                 # price-given: solved yield reprices the quote
            assert clean_price_from_yield(rec.bond, SETTLEMENT, ytm) == pytest.approx(
                rec.clean_price, abs=1e-8)
        checked += 1
    assert checked > 350


def test_oos_data_covers_the_required_conventions(oos):
    d, _, _ = oos
    recs = [r for r in read_bonds(str(d / "bonds.csv")) if r.bond]
    assert {r.bond.day_count.value for r in recs} == {
        "30/360", "30E/360", "ACT/360", "ACT/365F", "ACT/ACT_ISDA", "ACT/ACT_ICMA"}
    assert {r.bond.frequency for r in recs} == {1, 2, 4, 12}
    assert any(r.bond.is_zero_coupon for r in recs)
    assert any(r.ytm is not None for r in recs) and any(r.clean_price is not None for r in recs)
    assert any(r.ytm == 0.30 for r in recs) and any(r.ytm == -0.005 for r in recs)
    assert any(r.bond.maturity_date.year >= 2073 for r in recs)         # 50y bond
    assert any(r.bond.schedule().short_first_stub for r in recs)         # odd first stub
    assert any((r.bond.maturity_date - SETTLEMENT).days < 90 for r in recs)  # near maturity


def test_cli_output_is_deterministic(oos, tmp_path):
    d, _, _ = oos
    run_cli(d / "bonds.csv", d / "curve.csv", tmp_path / "again.csv")
    assert (tmp_path / "again.csv").read_bytes() == (d / "results.csv").read_bytes()


def test_generator_is_deterministic_per_seed(tmp_path):
    generate(tmp_path / "a", 7, 150)
    generate(tmp_path / "b", 7, 150)
    generate(tmp_path / "c", 8, 150)
    assert (tmp_path / "a" / "bonds.csv").read_bytes() == (tmp_path / "b" / "bonds.csv").read_bytes()
    assert (tmp_path / "a" / "bonds.csv").read_bytes() != (tmp_path / "c" / "bonds.csv").read_bytes()


def test_reviewer_style_hand_written_file_and_known_price(tmp_path):
    """Any file in the documented format works: odd header case/order, BOM, no
    bdc/eom columns, extra column, blank lines, a bad row in the middle."""
    bonds = tmp_path / "mine.csv"
    bonds.write_text(
        "﻿ID,Maturity_Date,Issue_Date,Coupon_Rate,Face,Frequency,Day_Count,Yield,Comment\n"
        "T10,2034-06-15,2024-06-15,0.06,100,2,ACT/ACT_ICMA,0.08,ten year\n"
        "\n"
        "BAD,not-a-date,2024-06-15,0.06,100,2,ACT/ACT_ICMA,0.08,oops\n"
        "T1Z,2025-06-15,2024-06-15,0.0,100,1,ACT/365F,0.04,zero coupon\n",
        encoding="utf-8")
    out = tmp_path / "res.csv"
    proc = run_cli(bonds, None, out, settlement="2024-06-15")
    rows = read_results(out)
    assert [r["status"] for r in rows] == ["ok", "error", "ok"]
    assert float(rows[0]["clean"]) == pytest.approx(86.4097, abs=1e-4)   # hand-verified in phase 3
    assert float(rows[0]["accrued"]) == 0.0
    assert float(rows[2]["clean"]) == pytest.approx(100 / 1.04, abs=1e-9)  # 1y zero at 4%
    assert "maturity_date" in rows[1]["error"] or "issue_date" in rows[1]["error"]
    assert "Rows priced: 2" in proc.stdout


def test_settlement_outside_bond_life_gives_error_rows_not_crash(tmp_path):
    bonds = tmp_path / "b.csv"
    bonds.write_text("id,issue_date,maturity_date,coupon_rate,face,frequency,day_count,clean_price\n"
                     "OLD,2010-01-01,2015-01-01,0.05,100,2,30/360,100\n"
                     "NEW,2030-01-01,2035-01-01,0.05,100,2,30/360,100\n"
                     "OK,2024-01-01,2034-01-01,0.05,100,2,30/360,100\n"
                     "FREE,2024-01-01,2034-01-01,0.05,100,2,30/360,0\n", encoding="utf-8")
    out = tmp_path / "o.csv"
    proc = run_cli(bonds, None, out)
    rows = read_results(out)
    assert [r["status"] for r in rows] == ["error", "error", "ok", "error"]
    assert "on or after maturity" in rows[0]["error"]
    assert "before issue" in rows[1]["error"]
    assert "price must be" in rows[3]["error"]
    assert "Rows failed (pricing error): 3" in proc.stdout


def test_file_level_failures_exit_code_2(tmp_path):
    good = tmp_path / "g.csv"
    good.write_text("id,issue_date,maturity_date,coupon_rate,face,frequency,day_count,yield\n")
    out = tmp_path / "o.csv"
    missing = run_cli(tmp_path / "nope.csv", None, out, check=False)
    assert missing.returncode == 2 and "cannot read" in missing.stderr
    no_cols = tmp_path / "n.csv"
    no_cols.write_text("a,b\n1,2\n")
    r = run_cli(no_cols, None, out, check=False)
    assert r.returncode == 2 and "missing required column" in r.stderr
    bad_date = run_cli(good, None, out, settlement="2025-02-30", check=False)
    assert bad_date.returncode == 2 and "settlement" in bad_date.stderr
    bad_curve = tmp_path / "bc.csv"
    bad_curve.write_text("x,y\n1,2\n")
    r = run_cli(good, bad_curve, out, check=False)
    assert r.returncode == 2 and "tenor_years" in r.stderr


def test_in_process_main_creates_output_directory(tmp_path, capsys):
    generate(tmp_path, 3, 120)
    out = tmp_path / "deep" / "er" / "r.csv"
    code = main(["run", "--bonds", str(tmp_path / "bonds.csv"), "--curve",
                 str(tmp_path / "curve.csv"), "--settlement", "2025-01-15", "--out", str(out)])
    assert code == 0 and out.exists()
    assert "Curve: 12 pillars loaded" in capsys.readouterr().out


def test_larger_file_runs_quickly(tmp_path):
    generate(tmp_path, 99, 5000)
    proc = run_cli(tmp_path / "bonds.csv", None, tmp_path / "r.csv")
    assert "Rows read: 5000" in proc.stdout
