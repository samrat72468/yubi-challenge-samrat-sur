# Yubi Challenge – Problem 1 – High-Precision Bond Pricing Engine

[![CI](https://github.com/samrat72468/yubi-challenge-samrat-sur/actions/workflows/ci.yml/badge.svg)](https://github.com/samrat72468/yubi-challenge-samrat-sur/actions/workflows/ci.yml)

Deterministic, high-throughput fixed-rate bond pricing engine (work in progress).

```bash
make run     # official one command (Docker)
make local   # no-Docker alternative (venv + pinned deps)
```

## Command line

```bash
python -m bondengine run --bonds data/bonds.csv --curve data/curve.csv \
    --settlement 2025-01-15 --out out/results.csv
```

One output row per input row, in order. A bad row never stops the run: it gets
`status=error` and a reason; the summary lists rows priced / rejected / failed and time taken.
Exit code 0 on completion, 2 for file-level problems (unreadable file, missing column, bad date argument).

### Bonds CSV
Header names are case-insensitive, column order is free, extra columns are ignored, blank lines are skipped.

| column | required | meaning |
|---|---|---|
| `id` | yes | free text |
| `issue_date`, `maturity_date` | yes | strict `YYYY-MM-DD` |
| `coupon_rate` | yes | decimal, `0.05` = 5%; `0` = zero-coupon |
| `face` | yes | principal, > 0 |
| `frequency` | yes | coupons per year: 1, 2, 4, 12 |
| `day_count` | yes | `30/360`, `30E/360`, `ACT/360`, `ACT/365F`, `ACT/ACT_ISDA`, `ACT/ACT_ICMA` |
| `bdc` | no | `UNADJUSTED` (default), `FOLLOWING`, `MODIFIED_FOLLOWING`, `PRECEDING` |
| `eom` | no | `true`/`false` (default false) |
| `yield` **or** `clean_price` | one per row | annual yield (decimal) or clean price per 100 |

```csv
id,issue_date,maturity_date,coupon_rate,face,frequency,day_count,bdc,eom,yield,clean_price
B00001,2018-11-01,2035-10-06,0.06028,10000,1,30/360,MODIFIED_FOLLOWING,false,0.053933,
B00002,2022-06-16,2030-10-15,0.01679,100,2,30/360,FOLLOWING,true,,94.5191
```

### Curve CSV
```csv
tenor_years,zero_rate
1.0,0.032276
10.0,0.044119
```

### Results CSV
`id, clean, dirty, accrued, ytm, macaulay_duration, mod_duration, convexity, dv01, curve_price, z_spread, status, error`
Prices, accrued and DV01 are per 100 face.

- `curve_price`: clean price from discounting each flow on the zero curve (continuous compounding,
  linear interpolation on zero rates, flat extrapolation; time = ACT/365F years from settlement).
- `z_spread`: the parallel shift (continuous, decimal) of the curve that reprices the bond to its
  market clean price (`clean`, either given or implied by the input yield).
- `status`: `ok`, `partial` (yield analytics fine, curve step failed for that row; see `error`) or `error`.
- A missing, unreadable or invalid curve file never stops the run: `curve_price` and `z_spread` stay
  blank, and the summary and stderr say why. Without `--curve` they are blank too.
