"""Database-filtered research reads preserve evidence clocks and revision history."""

from datetime import UTC, datetime, timedelta, timezone
from types import SimpleNamespace

import pytest

import src.runtime.evidence as evidence_module
from src.runtime.evidence import EvidenceService
from src.runtime.models import DataProfile, MarketEvent, RuntimeConfig
from src.runtime.store import Store

NOW = datetime(2026, 9, 28, 15, tzinfo=UTC)
PAST = NOW - timedelta(minutes=20)


def event(**updates):
    values = {
        "symbol": "TEST",
        "source": "fixture",
        "source_version": "v1",
        "event_type": "bar",
        "effective_event_time": PAST,
        "received_at": PAST,
        "available_at": PAST,
        "feed": "sip",
        "quality_class": "genuine",
        "price": "100",
    }
    return MarketEvent(**{**values, **updates})


@pytest.fixture
def evidence(tmp_path):
    store = Store(tmp_path / "research.sqlite3")
    service = EvidenceService(store, RuntimeConfig(symbols=("TEST",)), "paper:fixture")
    yield service
    store.close()


def legacy_market(service, now, symbol=None, event_type=None):
    """The pre-optimization selection, including its global window and stable ties."""
    rows = service.store.db.execute(
        "SELECT body FROM records WHERE kind='market_events' AND scope=? "
        "AND json_extract(body, '$.feed') != 'iex' ORDER BY sequence DESC LIMIT ?",
        (service.scope, evidence_module.MARKET_READ_LIMIT),
    ).fetchall()
    selected = [MarketEvent.model_validate_json(row["body"]) for row in rows]
    selected = [
        row for row in selected
        if service.clock.eligible(row, now)
        and (symbol is None or row.symbol == symbol)
        and (event_type is None or row.event_type == event_type)
    ]
    latest = {}
    for row in sorted(selected, key=lambda item: (item.available_at, item.source_version)):
        latest[(row.symbol, row.event_type, row.effective_event_time)] = row
    return sorted(latest.values(), key=lambda item: item.effective_event_time)


@pytest.mark.parametrize("profile", list(DataProfile))
@pytest.mark.parametrize("symbol,event_type", [(None, None), ("TEST", None), ("TEST", "bar")])
def test_market_matches_legacy_clocks_revisions_and_order(evidence, profile, symbol, event_type):
    evidence.config = evidence.config.model_copy(update={"data_profile": profile})
    evidence.clock = evidence_module.EvidenceClock(profile, 2)
    cutoff = evidence.clock.signal_as_of(NOW)
    values = [
        event(symbol="SECOND"),
        event(price="101"),
        event(price="102"),  # Exact revision ties historically prefer the older row.
        event(source_version="v2", price="103"),
        event(available_at=PAST + timedelta(seconds=1), price="104"),
        event(event_type="quote", bid="99", ask="101"),
        event(event_type="trade"),
        event(symbol="OPTION", feed="opra"),
        event(symbol="INDICATIVE", feed="indicative", quality_class="indicative"),
        event(symbol="IEX", feed="iex"),
        event(symbol="INCOMPLETE", complete=False),
        event(symbol="FUTURE_RECEIPT", received_at=NOW + timedelta(microseconds=1)),
        event(symbol="FUTURE_AVAILABILITY", available_at=NOW + timedelta(microseconds=1)),
        event(symbol="FUTURE_EVENT", effective_event_time=cutoff + timedelta(microseconds=1)),
        event(symbol="BOUNDARY", effective_event_time=cutoff, available_at=NOW, received_at=NOW),
        event(symbol="OLDER", effective_event_time=PAST - timedelta(seconds=1)),
    ]
    for value in values:
        evidence.store.put("market_events", value, evidence.scope)
    evidence.store.put("market_events", event(symbol="OTHER_SCOPE"), "paper:other")
    expected = legacy_market(evidence, NOW, symbol, event_type)
    actual = evidence.market(NOW, symbol, event_type)
    assert actual == expected
    offset_now = NOW.astimezone(timezone(timedelta(hours=3)))
    assert actual == evidence.market(offset_now, symbol, event_type)


def test_global_window_is_not_extended_by_symbol_or_eligibility_filters(evidence, monkeypatch):
    monkeypatch.setattr(evidence_module, "MARKET_READ_LIMIT", 4)
    excluded = evidence.ingest_market(event(source_version="outside-window"))
    included = evidence.ingest_market(event(source_version="inside-window"))
    evidence.ingest_market(event(symbol="OTHER"))
    evidence.ingest_market(event(symbol="FUTURE", available_at=NOW + timedelta(seconds=1)))
    evidence.ingest_market(event(symbol="INCOMPLETE", complete=False))
    for number in range(12):
        evidence.ingest_market(event(symbol=f"IEX-{number}", feed="iex"))
        evidence.store.put("market_events", event(symbol=f"FOREIGN-{number}"), "paper:other")
    assert [row.id for row in evidence.market(NOW, "TEST")] == [included]
    assert excluded not in {row.id for row in evidence.market(NOW)}
    assert evidence.market(NOW) == legacy_market(evidence, NOW)
    assert evidence.market_watermarks(NOW) == {"TEST": PAST, "OTHER": PAST}


@pytest.mark.parametrize("offset_encoding", [False, True])
def test_microsecond_boundaries_and_utc_serializations(evidence, offset_encoding):
    cutoff = evidence.clock.signal_as_of(NOW)
    stamps = (cutoff - timedelta(microseconds=1), cutoff, cutoff + timedelta(microseconds=1))
    for index, stamp in enumerate(stamps):
        value = event(symbol=f"BOUNDARY-{index}", effective_event_time=stamp).model_dump(
            mode="json"
        )
        if offset_encoding:
            for field in ("effective_event_time", "available_at", "received_at"):
                value[field] = datetime.fromisoformat(value[field]).isoformat()
        evidence.store.put("market_events", value, evidence.scope)
    assert evidence.market(NOW) == legacy_market(evidence, NOW)
    assert evidence.market_watermarks(NOW) == {
        "BOUNDARY-0": cutoff - timedelta(microseconds=1), "BOUNDARY-1": cutoff,
    }
    assert evidence.market_watermarks(NOW, after=cutoff - timedelta(microseconds=1),
                                      through=cutoff) == {"BOUNDARY-1": cutoff}


def test_only_matching_eligible_records_are_materialized(evidence, monkeypatch):
    selected = evidence.ingest_market(event())
    for number in range(150):
        evidence.ingest_market(event(symbol=f"UNRELATED-{number}"))
    evidence.ingest_market(event(event_type="quote"))
    evidence.ingest_market(event(source_version="future", received_at=NOW + timedelta(seconds=1)))
    original = MarketEvent.model_validate_json
    parsed = []

    def observe(body, *args, **kwargs):
        value = original(body, *args, **kwargs)
        parsed.append(value.id)
        return value

    monkeypatch.setattr(MarketEvent, "model_validate_json", staticmethod(observe))
    assert [value.id for value in evidence.market(NOW, "TEST", "bar")] == [selected]
    assert parsed == [selected]


def test_watermarks_and_context_use_no_market_models(evidence, monkeypatch):
    evidence.ingest_market(event())
    evidence.ingest_market(
        event(event_type="quote", effective_event_time=PAST + timedelta(seconds=1))
    )
    evidence.ingest_market(event(symbol="FUTURE", received_at=NOW + timedelta(seconds=1)))

    def unexpected(*args, **kwargs):
        pytest.fail("summary query materialized market records")

    monkeypatch.setattr(MarketEvent, "model_validate", unexpected)
    monkeypatch.setattr(MarketEvent, "model_validate_json", unexpected)
    monkeypatch.setattr(evidence, "market", unexpected)
    assert evidence.market_watermarks(NOW, event_type="bar") == {"TEST": PAST}
    assert evidence.market_watermarks(NOW, after=PAST, through=PAST) == {}
    context = evidence.context(NOW, ("TEST", "MISSING"))
    assert context.watermarks == (("TEST", PAST + timedelta(seconds=1)),)
    assert context.blockers == ("MISSING_SYMBOL:MISSING", "ADDITIONAL_LAG:TEST")


def test_freeze_materializes_market_once_and_reuses_watermarks(evidence, monkeypatch):
    selected = evidence.ingest_market(event())
    original = evidence.market
    calls = []

    def observe(*args, **kwargs):
        calls.append(True)
        return original(*args, **kwargs)

    monkeypatch.setattr(evidence, "market", observe)
    monkeypatch.setattr(
        evidence, "market_watermarks", lambda *args, **kwargs: pytest.fail("duplicate market read")
    )
    snapshot = evidence.freeze("session", SimpleNamespace(id="account"), NOW)
    assert snapshot.evidence_ids == (selected,)
    assert snapshot.data_context.watermarks == (("TEST", PAST),)
    assert len(calls) == 1


def test_read_is_consistent_while_another_connection_adds_a_revision(evidence, monkeypatch):
    first = evidence.ingest_market(event())
    writer = Store(evidence.store.path)
    original = MarketEvent.model_validate_json
    correction = event(source_version="v2", available_at=NOW, price="101")
    inserted = False

    def observe(body, *args, **kwargs):
        nonlocal inserted
        if not inserted:
            inserted = True
            writer.put("market_events", correction, evidence.scope)
        return original(body, *args, **kwargs)

    monkeypatch.setattr(MarketEvent, "model_validate_json", staticmethod(observe))
    try:
        assert [row.id for row in evidence.market(NOW)] == [first]
        assert [row.id for row in evidence.market(NOW)] == [correction.id]
    finally:
        writer.close()


def test_read_only_store_needs_no_index_migration(evidence):
    selected = evidence.ingest_market(event())
    evidence.store.db.execute("DROP INDEX records_research_window")
    evidence.store.db.execute("DROP INDEX records_research_symbol")
    reader = Store(evidence.store.path, read_only=True)
    try:
        service = EvidenceService(reader, evidence.config, evidence.scope)
        assert [row.id for row in service.market(NOW)] == [selected]
        assert service.market_watermarks(NOW) == {"TEST": PAST}
        assert reader.db.execute("PRAGMA query_only").fetchone()[0] == 1
    finally:
        reader.close()
