from datetime import UTC, datetime, timedelta
from zoneinfo import ZoneInfo

import pytest
from fastapi.testclient import TestClient

from app.core.settings import Settings
from app.main import create_app
from app.metrics.calendar import Calendar, CalendarError, parse_shifts
from app.metrics.compute import MetricSpec, compute
from app.platform.filters import EventFilter
from app.platform.types import Event, EventCategory
from app.storage.db import make_engine, upgrade_database
from app.storage.events import EventStore

NY = ZoneInfo("America/New_York")
SHIFTS = parse_shifts(["06:00-14:00", "14:00-22:00", "22:00-06:00"])
CAL = Calendar(NY, SHIFTS)


def row(at: datetime, category: str = "counted", *, track: str | None = None,
        zone: str | None = None, seconds: float | None = None) -> dict:
    return {"recorded_at": at.isoformat(), "ts": 0.0, "category": category, "camera_id": "cam0",
            "station_id": "s1", "track_id": track, "zone_id": zone, "subject": None,
            "observed_action": None, "score": None,
            "evidence": {} if seconds is None else {"seconds": seconds}}


@pytest.mark.parametrize("bad", [[], ["06:00-14:00"], ["06:00-14:00", "13:00-06:00"],
                                 ["6:00-14:00", "14:00-06:00"]])
def test_shifts_must_cover_the_day_exactly_once(bad):
    with pytest.raises(CalendarError):
        parse_shifts(bad)


def test_a_night_shift_belongs_to_the_day_it_starts():
    late = CAL.bucket(datetime(2026, 12, 1, 23, 30, tzinfo=NY), "shift")
    early = CAL.bucket(datetime(2026, 12, 2, 3, 0, tzinfo=NY), "shift")

    assert late == early
    assert late.label == "2026-12-01 shift 3"
    assert (late.end - late.start) == timedelta(hours=8)


def test_hours_follow_the_clock_through_daylight_saving():
    day = datetime(2026, 11, 1, tzinfo=NY)  # clocks go back at 02:00 EDT
    hours = list(CAL.buckets(day, day + timedelta(days=1), "hour"))
    first_one = datetime(2026, 11, 1, 5, 30, tzinfo=UTC)  # 01:30 EDT
    second_one = datetime(2026, 11, 1, 6, 30, tzinfo=UTC)  # 01:30 EST

    assert len(hours) == 25
    assert CAL.bucket(first_one, "hour").start.timestamp() != CAL.bucket(
        second_one, "hour").start.timestamp()
    assert CAL.bucket(second_one, "hour").label == "2026-11-01 01:00 (again)"
    assert len(list(CAL.buckets(day, day + timedelta(days=1), "day"))) == 1


def test_count_per_hour_includes_empty_hours():
    start = datetime(2026, 12, 1, 9, tzinfo=NY)
    rows = [row(start + timedelta(minutes=m)) for m in (5, 10, 130)]
    result = compute(MetricSpec(name="m"), rows, start, start + timedelta(hours=3), CAL)

    assert [b["value"] for b in result["buckets"]] == [2, 0, 1]
    assert result["total"] == 3 and result["events_read"] == 3
    assert result["buckets"][0]["label"] == "2026-12-01 09:00"


@pytest.mark.parametrize("measure,expected", [
    ("distinct_tracks", 2), ("sum", 10.0), ("mean", 2.5), ("p50", 2.0), ("p95", 4.0),
    ("max", 4.0)])
def test_measures(measure, expected):
    start = datetime(2026, 12, 1, 9, tzinfo=NY)
    rows = [row(start, track="1", seconds=1), row(start, track="1", seconds=2),
            row(start, track="2", seconds=3), row(start, track=None, seconds=4)]
    spec = MetricSpec(name="m", measure=measure, period="day")

    assert compute(spec, rows, start, start + timedelta(hours=1), CAL)["total"] == expected


def test_share_of_time_uses_the_part_of_the_period_asked_for():
    start = datetime(2026, 12, 1, 9, tzinfo=NY)
    rows = [row(start, "idle_ended", seconds=900)]  # 15 min idle
    spec = MetricSpec(name="m", measure="share_of_time", period="hour")
    result = compute(spec, rows, start, start + timedelta(minutes=30), CAL)

    assert result["buckets"][0]["value"] == 50.0  # 15 of the 30 minutes asked for
    assert result["unit"] == "%"


def test_groups_fold_the_tail_into_other():
    start = datetime(2026, 12, 1, 9, tzinfo=NY)
    rows = [row(start, zone=f"z{i}") for i in range(10) for _ in range(10 - i)]
    spec = MetricSpec(name="m", group_by="zone")
    [bucket] = compute(spec, rows, start, start + timedelta(hours=1), CAL)["buckets"]

    groups = {(g["kind"], g["name"]): g["value"] for g in bucket["groups"]}
    assert len(groups) == 8 and groups[("value", "z0")] == 10
    assert groups[("other", "")] == 3 + 2 + 1  # 7 named groups; z7, z8, z9 fold


def test_real_groups_named_other_or_none_do_not_mix_with_made_up_ones():
    start = datetime(2026, 12, 1, 9, tzinfo=NY)
    rows = [row(start, zone="other")] * 2 + [row(start, zone=None)] + [row(start, zone="z")]
    [bucket] = compute(MetricSpec(name="m", group_by="zone"), rows, start,
                       start + timedelta(hours=1), CAL)["buckets"]

    assert [(g["kind"], g["name"], g["value"]) for g in bucket["groups"]] == [
        ("value", "other", 2), ("value", "z", 1), ("none", "", 1)]


def test_stored_events_are_read_by_recorded_time(tmp_path):
    store = EventStore(make_engine("sqlite://"))
    upgrade_database(store._engine)
    store.write([Event(EventCategory.COUNTED, 1.0, "cam0", observed_action="placements"),
                 Event(EventCategory.ZONE_ENTERED, 2.0, "cam0", zone_id="spot")],
                station_id="s1", deployment_revision=None)
    now = datetime.now(UTC)
    rows, cut = store.between(now - timedelta(minutes=5), now + timedelta(minutes=5),
                              where=EventFilter(action="placements"))
    later, _ = store.between(now + timedelta(minutes=5), now + timedelta(minutes=10))
    some, truncated = store.between(now - timedelta(minutes=5), now + timedelta(minutes=5),
                                    limit=1)

    assert [r["category"] for r in rows] == ["counted"] and not cut
    assert later == [] and len(some) == 1 and truncated


def test_metrics_api_saves_lists_and_computes(tmp_path):
    with TestClient(create_app(Settings(data_dir=tmp_path, timezone="America/New_York"))) as c:
        names = [m["name"] for m in c.get("/v1/metrics").json()]
        assert "placements-per-hour" in names  # example copied in

        events = [Event(EventCategory.COUNTED, float(i), "cam0", observed_action="placements")
                  for i in range(3)]
        c.app.state.events.write(events, station_id="s1", deployment_revision=None)
        now = datetime.now(UTC)
        window = {"from": (now - timedelta(hours=1)).isoformat(),
                  "to": (now + timedelta(minutes=1)).isoformat()}
        values = c.get("/v1/metrics/placements-per-hour/values", params=window).json()
        assert values["total"] == 3 and values["timezone"] == "America/New_York"

        spec = {"name": "mine", "where": {"categories": ["counted"]}, "measure": "count",
                "period": "day"}
        assert c.put("/v1/metrics/mine", json=spec).status_code == 200
        assert c.put("/v1/metrics/other", json=spec).status_code == 422  # name mismatch
        assert c.post("/v1/metrics/query", json={"spec": spec, **window}).json()["total"] == 3
        assert c.get("/v1/metrics/mine/values", params={
            "from": "2026-01-01T00:00:00Z", "to": "2026-12-31T00:00:00Z"}).status_code == 422
        assert c.delete("/v1/metrics/mine").status_code == 204
        assert c.get("/v1/metrics/mine").status_code == 404


def test_a_bad_calendar_setting_disables_only_metrics(tmp_path):
    with TestClient(create_app(Settings(data_dir=tmp_path, shifts=["06:00-14:00"]))) as c:
        assert c.get("/health").status_code == 200
        response = c.get("/v1/metrics/placements-per-hour/values")
        assert response.status_code == 500 and "cover every minute" in response.json()["detail"]


@pytest.mark.parametrize("day", [datetime(2026, 4, 5), datetime(2026, 10, 4)])
def test_half_hour_clock_changes_still_give_ordered_hours(day):
    howe = Calendar(ZoneInfo("Australia/Lord_Howe"), SHIFTS)
    start = day.replace(tzinfo=ZoneInfo("Australia/Lord_Howe"))
    hours = howe.buckets(start, start + timedelta(days=1), "hour")
    edges = [(b.start.timestamp(), b.end.timestamp()) for b in hours]

    assert all(a < b for a, b in edges)
    assert all(edges[i][1] == edges[i + 1][0] for i in range(len(edges) - 1))  # no gaps
    assert edges[-1][1] - edges[0][0] == pytest.approx(
        (start + timedelta(days=1)).timestamp() - start.timestamp(), abs=3600)


def test_shift_starts_in_a_skipped_hour_do_not_overlap():
    cal = Calendar(NY, parse_shifts(["00:00-02:30", "02:30-03:00", "03:00-00:00"]))
    day = datetime(2026, 3, 8, tzinfo=NY)  # 02:00 to 03:00 does not exist
    shifts = cal.buckets(day, day + timedelta(days=1), "shift")
    edges = [(b.start.timestamp(), b.end.timestamp()) for b in shifts]

    assert all(edges[i][1] == edges[i + 1][0] for i in range(len(edges) - 1))
    labels = [b.label for b in shifts]
    assert labels == ["2026-03-08 shift 1", "2026-03-08 shift 3"]  # shift 2 has no time
    at_0315 = datetime(2026, 3, 8, 3, 15, tzinfo=NY)
    assert cal.bucket(at_0315, "shift").label == "2026-03-08 shift 3"


def test_the_hour_after_a_skipped_hour_keeps_its_own_label():
    day = datetime(2026, 3, 8, tzinfo=NY)  # 02:00 to 03:00 does not exist
    labels = [b.label for b in CAL.buckets(day, day + timedelta(days=1), "hour")]

    assert len(labels) == 23 and "2026-03-08 02:00" not in labels
    assert labels[2] == "2026-03-08 03:00"


def test_a_half_hour_jump_forward_has_no_phantom_repeated_hour():
    howe = Calendar(ZoneInfo("Australia/Lord_Howe"), SHIFTS)
    day = datetime(2026, 10, 4, tzinfo=ZoneInfo("Australia/Lord_Howe"))
    labels = [b.label for b in howe.buckets(day, day + timedelta(days=1), "hour")]

    assert not any("again" in label for label in labels)


def test_a_metric_file_must_carry_its_own_name(tmp_path):
    import json

    from app.metrics.library import MetricInvalid, MetricLibrary
    lib = MetricLibrary(tmp_path)
    (tmp_path / "a.json").write_text(json.dumps({"name": "b"}), encoding="utf-8")
    (tmp_path / "broken.json").write_text("{", encoding="utf-8")

    assert lib.list() == []
    with pytest.raises(MetricInvalid, match="names must match"):
        lib.get("a")
    with pytest.raises(MetricInvalid):
        lib.get("broken")


def test_a_moment_in_the_repeated_hour_finds_its_own_hour():
    second = datetime(2026, 11, 1, 1, 30, tzinfo=NY, fold=1)  # 01:30 EST, the second time

    assert CAL.bucket(second, "hour").label == "2026-11-01 01:00 (again)"
