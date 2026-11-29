"""Automatic stock entitlement selection and separate current-bar confirmations."""

import asyncio
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from src.runtime.broker import AlpacaMarket
from src.runtime.evidence import EvidenceClock, EvidenceService, SnapshotDataReader
from src.runtime.models import MarketEvent, RuntimeConfig, TradingSession
from src.runtime.service import SessionService, replay_fixture
from src.runtime.store import Store


NOW = datetime(2026, 9, 9, 13, 35, 5, tzinfo=timezone.utc)
SESSION = TradingSession(
    id="US_EQUITIES:2026-09-09",
    session_date="2026-09-09",
    calendar_version="fixture",
    open=NOW.replace(minute=30, second=0),
    close=NOW.replace(hour=20, minute=0, second=0),
)


class EndpointError(Exception):
    def __init__(self, status, message):
        super().__init__(message)
        self.status_code = status


def market_adapter():
    from queue import Queue
    from threading import RLock

    market = AlpacaMarket.__new__(AlpacaMarket)
    market.config = RuntimeConfig(stock_feed_policy="auto", entitlement_boundary_buffer=5)
    market.stock = Mock()
    market.events = Queue()
    market.gaps, market.cursors, market.health = [], {}, {}
    market.event_sink = None
    market.stream, market.subscribed = None, set()
    market._stream_lock = RLock()
    market.key, market.secret = "offline", "offline"
    return market


def denial():
    return EndpointError(403, "subscription does not permit querying recent SIP data")


@pytest.mark.parametrize("subscribed", [True, False])
def test_startup_selects_feed_from_sip_entitlement(subscribed):
    market = market_adapter()
    market.stock.get_stock_latest_quote.side_effect = [{}] if subscribed else [denial(), {}]
    config, evidence = market.select_stock_feed("offline", NOW, ("TEST",))
    feeds = [call.args[0].feed.value for call in market.stock.get_stock_latest_quote.call_args_list]
    assert feeds == (["sip"] if subscribed else ["sip", "iex"])
    assert config.stock_confirmation_feed == config.stock_execution_feed == feeds[-1]
    assert config.data_profile == ("SUBSCRIBED_REALTIME" if subscribed else "FREE_DELAYED")
    assert evidence.outcome == ("AVAILABLE" if subscribed else "UNAVAILABLE")
    clock = EvidenceClock(config.data_profile, config.entitlement_boundary_buffer)
    assert clock.signal_as_of(NOW) == NOW - timedelta(seconds=0 if subscribed else 905)
    assert config.execution_mode == "shadow" and not config.live_trading_enabled


@pytest.mark.parametrize(
    "error",
    [
        TimeoutError("network timeout"),
        EndpointError(401, "invalid credentials"),
        EndpointError(403, "forbidden"),
        EndpointError(429, "subscription rate limit"),
        EndpointError(500, "subscription does not permit querying recent SIP data"),
    ],
)
def test_unknown_entitlement_does_not_select_free_path(error):
    market = market_adapter()
    market.stock.get_stock_latest_quote.side_effect = error
    with pytest.raises(RuntimeError, match="SIP_ENTITLEMENT_UNVERIFIED"):
        market.select_stock_feed("offline", NOW, ("TEST",))
    assert market.stock.get_stock_latest_quote.call_count == 1
    assert market.config.stock_confirmation_feed is None


def test_unavailable_iex_does_not_complete_selection():
    market = market_adapter()
    market.stock.get_stock_latest_quote.side_effect = [denial(), TimeoutError("offline")]
    with pytest.raises(TimeoutError):
        market.select_stock_feed("offline", NOW, ())
    assert market.config.stock_confirmation_feed is None


def test_service_selects_once_and_keeps_choice_on_later_transport_failure(tmp_path):
    market = market_adapter()
    config = market.config.model_copy(
        update={
            "account_id": "offline",
            "symbols": ("TEST",),
            "database_path": str(tmp_path / "selection.sqlite3"),
        }
    )
    market.config = config
    market.stock.get_stock_latest_quote.side_effect = [denial(), {}, {}, TimeoutError("offline")]
    market.select_stock_feed = Mock(wraps=market.select_stock_feed)
    service = SessionService(config, market=market)
    try:
        service._probe(NOW)
        assert service.config.stock_confirmation_feed == "iex"
        assert service._stock_data_available(NOW)
        assert service.evidence.clock.delay_seconds == 900
        service.price_ready = True
        service._probe(NOW + timedelta(seconds=1))
        assert market.select_stock_feed.call_count == 1
        assert not service.price_ready
        assert service.config.stock_confirmation_feed == "iex"
        assert (
            service.store.projection("configuration", service.scope)["stock_confirmation_feed"]
            == "iex"
        )
    finally:
        service._research_pool.shutdown()
        service._collection_pool.shutdown()
        service.store.close()


def test_hybrid_collection_recovers_current_iex_and_delayed_sip_separately(monkeypatch):
    market = market_adapter()
    market.config = market.config.model_copy(
        update={
            "stock_execution_feed": "iex",
            "stock_confirmation_feed": "iex",
        }
    )
    market.stock.get_stock_latest_quote.return_value = {}
    market.start_stream = Mock()
    monkeypatch.setattr("src.runtime.broker.utc_now", lambda: NOW)

    def history(request):
        stamp = NOW.replace(second=0) - timedelta(minutes=1 if request.feed.value == "iex" else 20)
        bar = SimpleNamespace(
            symbol="TEST", timestamp=stamp, open=100, high=101, low=99, close=100, volume=100
        )
        partial = SimpleNamespace(**{**vars(bar), "timestamp": NOW.replace(second=0)})
        return SimpleNamespace(data={"TEST": [bar, partial]})

    market.stock.get_stock_bars.side_effect = history
    events, _ = market.collect(("TEST",), NOW)
    requests = [call.args[0] for call in market.stock.get_stock_bars.call_args_list]
    assert [
        (request.feed.value, request.end.replace(tzinfo=timezone.utc)) for request in requests
    ] == [
        ("iex", NOW),
        ("sip", NOW - timedelta(seconds=905)),
    ]
    assert {event.feed for event in events} == {"iex", "sip"}
    assert all(event.effective_event_time <= NOW for event in events)
    assert market.confirmation_cursors["TEST"] > market.cursors["TEST"]


def test_iex_stream_labels_bars_and_subscribes_to_corrections(monkeypatch):
    market = market_adapter()
    market.config = market.config.model_copy(
        update={
            "stock_execution_feed": "iex",
            "stock_confirmation_feed": "iex",
        }
    )
    stream = Mock()
    monkeypatch.setattr("alpaca.data.live.StockDataStream", Mock(return_value=stream))
    monkeypatch.setattr("src.runtime.broker.threading.Thread", Mock())
    monkeypatch.setattr("src.runtime.broker.utc_now", lambda: NOW)
    market.start_stream(("TEST",))
    handler = stream.subscribe_bars.call_args.args[0]
    assert stream.subscribe_updated_bars.call_args.args[0] is handler
    bar = SimpleNamespace(
        symbol="TEST",
        timestamp=NOW.replace(second=0) - timedelta(minutes=1),
        open=100,
        high=101,
        low=99,
        close=100,
        volume=100,
    )
    asyncio.run(handler(bar))
    event = market.events.get_nowait()
    assert event.feed == "iex" and event.event_type == "bar"


def minute(number, feed="iex", **updates):
    stamp = SESSION.open + timedelta(minutes=number)
    values = dict(
        symbol="TEST",
        source="fixture",
        source_version=str(number),
        event_type="bar",
        effective_event_time=stamp,
        interval_start=stamp - timedelta(minutes=1),
        received_at=NOW,
        available_at=NOW,
        feed=feed,
        quality_class="genuine",
        price=100,
        open_price=100,
        high_price=101,
        low_price=99,
        volume=100,
    )
    values.update(updates)
    return MarketEvent(**values)


@pytest.mark.parametrize("missing", [False, True])
def test_current_iex_confirmation_is_separate_from_delayed_research(tmp_path, missing):
    config = RuntimeConfig(
        stock_feed_policy="auto",
        stock_confirmation_feed="iex",
        stock_execution_feed="iex",
        signal_timeframe="5Min",
    )
    store = Store(tmp_path / "evidence.sqlite3")
    evidence = EvidenceService(store, config, "paper:offline")
    try:
        for number in range(1, 6):
            evidence.ingest_market(minute(number, feed="sip"))
            if number != 3 or not missing:
                evidence.ingest_market(minute(number))
        old = minute(
            1,
            feed="sip",
            effective_event_time=NOW - timedelta(minutes=30),
            interval_start=NOW - timedelta(minutes=31),
        )
        old_id = evidence.ingest_market(old)
        bars = evidence.confirmation_market(NOW, "TEST", sessions=(SESSION,))
        assert len(bars) == (0 if missing else 1)
        if bars:
            assert bars[0].feed == "iex" and bars[0].timeframe == "5Min"
        assert (
            evidence.confirmation_market(NOW + timedelta(minutes=15), "TEST", sessions=(SESSION,))
            == []
        )
        snapshot = evidence.freeze(SESSION.id, SimpleNamespace(id="account"), NOW)
        assert snapshot.evidence_ids == (old_id,)
        assert all(event.feed == "sip" for event in SnapshotDataReader(store, snapshot).market())
    finally:
        store.close()


@pytest.mark.parametrize("policy", ["auto", "configured"])
def test_hybrid_replay_confirms_at_current_bar_without_delayed_wait(tmp_path, policy):
    fixture = json.loads((Path(__file__).parent / "fixtures/gauss_session_day.json").read_text())
    fixture["config"].update(stock_feed_policy=policy, stock_confirmation_feed="iex", stock_execution_feed="iex")
    for step in fixture["steps"]:
        for event in step.get("market_events", []):
            if event["effective_event_time"].startswith("2026-09-09"):
                event["feed"] = "iex"
    report = replay_fixture(fixture, database_path=tmp_path / "replay.sqlite3")
    assert report["broker_writes"] == 0
    assert report["orders"]
    assert "13:35:05" in report["orders"][0]["decision_time"]
    assert all(
        snapshot["data_context"]["configured_delay_seconds"] == 900
        for snapshot in report["snapshots"]
    )


def test_explicit_profile_override_disables_auto_selection(tmp_path):
    from gauss_bot import load_configuration, parser

    path = tmp_path / "settings.toml"
    path.write_text('[gauss.data]\nstock_feed_policy="auto"\n')
    config = load_configuration(
        parser().parse_args(
            [
                "--config",
                str(path),
                "--data-profile",
                "SUBSCRIBED_REALTIME",
            ]
        )
    )
    assert config.stock_feed_policy == "configured"
    assert config.data_profile == "SUBSCRIBED_REALTIME"
