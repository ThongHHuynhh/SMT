"""Periods on the site's calendar: hours, shifts and days in the site's time zone.

A range is cut into periods at boundary instants: every local hour, every local
midnight, or every shift start. Boundaries are built per local date and resolved to
real instants, then sorted and de-duplicated, and events are placed by binary search on
the same list, so enumeration and placement always agree, also when clocks change:

- A boundary in a skipped time (spring forward, also 30-minute changes) moves to the
  instant the clocks jump. Where it then meets a real boundary, the real one keeps its
  label; a period that ends up empty is dropped.
- A time counts as repeated only when both readings show that clock time. A repeated
  local hour (fall back) is two hours; the second one is labelled "(again)". A shift or
  day boundary in a repeated time uses its first occurrence.
- Shifts are built from their own start and end, so a shift that loses all its time to
  a clock change is dropped instead of taking another shift's time. A shift that runs
  past midnight belongs to the date it starts on.

Instants are compared as epoch timestamps: Python compares two datetimes with the same
tzinfo by clock reading, which is wrong in the repeated hour.
"""

import bisect
import re
from dataclasses import dataclass
from datetime import UTC, date, datetime, time, timedelta, tzinfo
from typing import Literal
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

Period = Literal["5min", "hour", "shift", "day"]
FIVE_MINUTES = 300.0
_SHIFT = re.compile(r"^([01]\d|2[0-3]):([0-5]\d)-([01]\d|2[0-3]):([0-5]\d)$")


class CalendarError(ValueError):
    pass


@dataclass(frozen=True, slots=True)
class Shift:
    name: str
    start: time
    end: time  # at or before start: the shift runs past midnight


def parse_shifts(specs: list[str]) -> tuple[Shift, ...]:
    """["06:00-14:00", ...]; together the shifts must cover every minute exactly once."""
    if not specs:
        raise CalendarError("at least one shift is needed")
    shifts = []
    for i, spec in enumerate(specs):
        m = _SHIFT.match(spec.strip())
        if not m:
            raise CalendarError(f"shift {spec!r}: use HH:MM-HH:MM")
        shifts.append(Shift(f"shift {i + 1}", time(int(m[1]), int(m[2])),
                            time(int(m[3]), int(m[4]))))
    minutes = [0] * (24 * 60)
    for shift in shifts:
        a = shift.start.hour * 60 + shift.start.minute
        b = shift.end.hour * 60 + shift.end.minute
        for m_ in range(a, b if b > a else b + 24 * 60):
            minutes[m_ % (24 * 60)] += 1
    if any(n != 1 for n in minutes):
        raise CalendarError("shifts must cover every minute of the day exactly once")
    return tuple(sorted(shifts, key=lambda s: s.start))


def site_zone(name: str) -> tzinfo | None:
    """The IANA zone (e.g. "Europe/London"), or None for this machine's local zone."""
    if not name:
        return None
    try:
        return ZoneInfo(name)
    except (ZoneInfoNotFoundError, ValueError) as exc:
        raise CalendarError(f"unknown time zone {name!r}") from exc


@dataclass(frozen=True, slots=True)
class Bucket:
    start: datetime  # aware, site time
    end: datetime
    label: str


class Calendar:
    def __init__(self, zone: tzinfo | None, shifts: tuple[Shift, ...]) -> None:
        self.zone = zone
        self.shifts = shifts

    def local(self, moment: datetime) -> datetime:
        aware = moment if moment.tzinfo else moment.replace(tzinfo=UTC)
        return aware.astimezone(self.zone) if self.zone else aware.astimezone()

    def _reading(self, wall: datetime, fold: int) -> float:
        """Epoch seconds of a local wall time (naive) read with ``fold``."""
        if self.zone:
            return wall.replace(tzinfo=self.zone, fold=fold).timestamp()
        return wall.replace(fold=fold).timestamp()  # naive: the machine's local rules

    def _wall(self, instant: float) -> datetime:
        return self.local(datetime.fromtimestamp(instant, UTC)).replace(tzinfo=None)

    def _resolve(self, wall: datetime) -> tuple[float, bool, float | None]:
        """(instant, real, repeat): the first instant showing ``wall``, or for a skipped
        time the instant the clocks jump (real=False); ``repeat`` is the second instant
        when the time occurs twice."""
        readings = sorted({self._reading(wall, 0), self._reading(wall, 1)})
        real = [t for t in readings if self._wall(t) == wall]
        if real:
            return real[0], True, real[1] if len(real) > 1 else None
        lo, hi = readings[0], readings[-1]  # the jump lies between the two readings
        while hi - lo > 0.25:
            mid = (lo + hi) / 2
            if self._wall(mid) >= wall:
                hi = mid
            else:
                lo = mid
        return float(round(hi)), False, None

    def _cuts(self, first: date, last: date, period: Period) -> list[tuple[float, str]]:
        """Hour or midnight boundaries in time order; real ones keep their labels."""
        real: dict[float, str] = {}
        moved: dict[float, str] = {}
        day = first
        while day <= last:
            walls = ([(datetime.combine(day, time(h)), f"{day:%Y-%m-%d} {h:02d}:00")
                      for h in range(24)] if period == "hour"
                     else [(datetime.combine(day, time()), f"{day:%Y-%m-%d}")])
            for wall, label in walls:
                instant, is_real, repeat = self._resolve(wall)
                (real if is_real else moved).setdefault(instant, label)
                if repeat is not None and period == "hour":
                    real.setdefault(repeat, f"{label} (again)")
            day += timedelta(days=1)
        return sorted({**moved, **real}.items())

    def _shift_spans(self, first: date, last: date) -> list[tuple[float, float, str]]:
        spans = []
        day = first
        while day <= last:
            for shift in self.shifts:
                end_day = day + timedelta(days=1) if shift.end <= shift.start else day
                a = self._resolve(datetime.combine(day, shift.start))[0]
                b = self._resolve(datetime.combine(end_day, shift.end))[0]
                if b > a:  # a shift can lose all its time to a clock change
                    spans.append((a, b, f"{day:%Y-%m-%d} {shift.name}"))
            day += timedelta(days=1)
        return sorted(spans)

    def buckets(self, start: datetime, end: datetime, period: Period) -> list[Bucket]:
        """Every period overlapping [start, end), in time order."""
        t0, t1 = start.timestamp(), end.timestamp()
        first = self.local(start).date() - timedelta(days=2)
        last = self.local(end).date() + timedelta(days=2)
        if period == "shift":
            spans = self._shift_spans(first, last)
        elif period == "5min":  # a fixed length: every zone in use is whole 5 minutes off UTC
            a = t0 // FIVE_MINUTES * FIVE_MINUTES
            spans = []
            while a < t1:
                label = f"{self.local(datetime.fromtimestamp(a, UTC)):%Y-%m-%d %H:%M}"
                spans.append((a, a + FIVE_MINUTES, label))
                a += FIVE_MINUTES
        else:
            cuts = self._cuts(first, last, period)
            spans = [(a, b, label) for (a, label), (b, _) in zip(cuts, cuts[1:], strict=False)]
        return [Bucket(self.local(datetime.fromtimestamp(a, UTC)),
                       self.local(datetime.fromtimestamp(b, UTC)), label)
                for a, b, label in spans if b > t0 and a < t1 and b > a]

    def bucket(self, moment: datetime, period: Period) -> Bucket:
        """The period that holds ``moment``."""
        moment = moment.astimezone(UTC)  # arithmetic in a zone would drop fold (repeat hour)
        [found] = [b for b in self.buckets(moment, moment + timedelta(microseconds=1), period)
                   if b.start.timestamp() <= moment.timestamp() < b.end.timestamp()]
        return found


class Placer:
    """Finds the bucket that holds a moment by binary search on the bucket starts."""

    def __init__(self, buckets: list[Bucket]) -> None:
        self._starts = [b.start.timestamp() for b in buckets]
        self._ends = [b.end.timestamp() for b in buckets]

    def index(self, moment: datetime) -> int | None:
        t = moment.timestamp()
        i = bisect.bisect_right(self._starts, t) - 1
        return i if 0 <= i < len(self._starts) and t < self._ends[i] else None
