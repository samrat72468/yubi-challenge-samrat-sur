"""Fixed-rate bond term sheet.

A bond is an immutable, validated description of the contract. All business
rules that make a term sheet invalid are rejected here, once, with a clear
message, so the pricing code can assume a sane bond.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import date, datetime
from typing import AbstractSet, Optional

from .calendar import BusinessDayConvention, parse_bdc
from .daycount import DayCount, parse_day_count
from .schedule import VALID_FREQUENCIES, Schedule, generate_schedule


def _is_plain_date(value) -> bool:
    # datetime is a subclass of date; reject it so timestamps cannot sneak in.
    return isinstance(value, date) and not isinstance(value, datetime)


@dataclass(frozen=True)
class FixedRateBond:
    """Plain-vanilla fixed coupon bond.

    coupon_rate  annual rate as a decimal (0.05 = 5%); 0 means zero-coupon.
    face         principal repaid at maturity (currency units).
    frequency    coupons per year: 1, 2, 4 or 12.
    day_count    DayCount member or its CSV name, e.g. "ACT/ACT_ICMA".
    bdc          business-day convention for payment dates.
    eom          end-of-month rule for the schedule.
    """
    id: str
    issue_date: date
    maturity_date: date
    coupon_rate: float
    face: float
    frequency: int
    day_count: DayCount
    bdc: BusinessDayConvention = BusinessDayConvention.UNADJUSTED
    eom: bool = False

    def __post_init__(self) -> None:
        # Strings are accepted for the two convention fields (CSV friendliness).
        if isinstance(self.day_count, str):
            object.__setattr__(self, "day_count", parse_day_count(self.day_count))
        if isinstance(self.bdc, str):
            object.__setattr__(self, "bdc", parse_bdc(self.bdc))
        if not isinstance(self.day_count, DayCount):
            raise ValueError("unknown day count %r" % (self.day_count,))
        if not isinstance(self.bdc, BusinessDayConvention):
            raise ValueError("unknown business day convention %r" % (self.bdc,))
        if not _is_plain_date(self.issue_date) or not _is_plain_date(self.maturity_date):
            raise ValueError("issue_date and maturity_date must be datetime.date values")
        if self.maturity_date <= self.issue_date:
            raise ValueError("maturity_date %s must be after issue_date %s"
                             % (self.maturity_date, self.issue_date))
        # `not (x > 0)` also rejects NaN.
        if not (isinstance(self.face, (int, float)) and math.isfinite(self.face)
                and self.face > 0):
            raise ValueError("face must be a positive finite number; got %r" % (self.face,))
        if not (isinstance(self.coupon_rate, (int, float)) and math.isfinite(self.coupon_rate)
                and self.coupon_rate >= 0):
            raise ValueError("coupon_rate must be a finite number >= 0; got %r"
                             % (self.coupon_rate,))
        if (not isinstance(self.frequency, int) or isinstance(self.frequency, bool)
                or self.frequency not in VALID_FREQUENCIES):
            raise ValueError("frequency must be one of 1, 2, 4, 12; got %r" % (self.frequency,))
        if not isinstance(self.eom, bool):
            raise ValueError("eom must be True or False; got %r" % (self.eom,))

    @property
    def is_zero_coupon(self) -> bool:
        return self.coupon_rate == 0

    def schedule(self, holidays: Optional[AbstractSet[date]] = None) -> Schedule:
        """Coupon schedule for this bond (see schedule.generate_schedule)."""
        return generate_schedule(self.issue_date, self.maturity_date, self.frequency,
                                 self.eom, self.bdc, holidays)
