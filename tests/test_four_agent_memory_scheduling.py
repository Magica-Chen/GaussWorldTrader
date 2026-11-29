"""Coverage checks use compact summaries and reuse completed, scoped research."""

from datetime import UTC, datetime, timedelta
from types import SimpleNamespace

import pytest

from src.runtime.evidence import EvidenceService
from src.runtime.models import MarketEvent, RuntimeConfig, TradingSession
from src.runtime.service import SessionService
from src.runtime.store import Store


@pytest.fixture
def runtime(tmp_path):
    now = datetime(2026, 9, 25, 20, 45, tzinfo=UTC)
    config = RuntimeConfig(symbols=("AAA", "BBB"))
    session = TradingSession(
        id="friday",
        session_date="2026-09-25",
        calendar_version="fixture",
        open=now.replace(hour=13, minute=30),
        close=now.replace(hour=20, minute=0),
    )
    store = Store(tmp_path / "coverage.sqlite3")
    scope = "paper:memory-fixture"
    evidence = EvidenceService(store, config, scope)
    value = SimpleNamespace(
        config=config,
        store=store,
        scope=scope,
        evidence=evidence,
        _research_holdings_ready=lambda: True,
    )
    yield value, session, now
    store.close()


def bar(value, session, symbol, *, offset=0):
    end = session.close + timedelta(minutes=offset)
    value.evidence.ingest_market(
        MarketEvent(
            symbol=symbol,
            source="fixture",
            source_version="v1",
            event_type="bar",
            effective_event_time=end,
            interval_start=end - timedelta(minutes=1),
            received_at=end,
            available_at=end,
            feed="sip",
            quality_class="genuine",
            price="100",
            open_price="100",
            high_price="100",
            low_price="100",
            volume="1000",
        )
    )


def test_coverage_requires_each_symbol_close_without_loading_market_models(runtime, monkeypatch):
    value, session, now = runtime
    monkeypatch.setattr(value.evidence, "market", lambda *a, **kw: pytest.fail("history loaded"))
    bar(value, session, "AAA")
    bar(value, session, "BBB", offset=-1)
    # A later observation must not stand in for the actual session close.
    bar(value, session, "BBB", offset=1)
    assert not SessionService._post_research_ready(value, session, now)
    bar(value, session, "BBB")
    assert SessionService._post_research_ready(value, session, now)
    assert not SessionService._post_research_ready(value, session, session.close)


def test_completed_job_skips_coverage_but_preserves_clock_holdings_and_policy_checks(
    runtime, monkeypatch
):
    value, session, now = runtime
    job_id = f"{value.scope}:PostGauss:{session.id}:{value.config.data_policy_version}"
    value.store.claim_job(job_id, "fixture", "test-owner", now, 60)
    value.store.finish_job(job_id, "COMPLETED", {})
    calls = []
    monkeypatch.setattr(
        value.evidence, "market_watermarks", lambda *a, **kw: calls.append(kw) or {}
    )
    assert SessionService._post_research_ready(value, session, now)
    assert calls == []
    value._research_holdings_ready = lambda: False
    assert not SessionService._post_research_ready(value, session, now)
    value._research_holdings_ready = lambda: True
    assert not SessionService._post_research_ready(value, session, session.close)
    value.config = value.config.model_copy(update={"data_policy_version": "new-policy"})
    assert not SessionService._post_research_ready(value, session, now)
    assert len(calls) == 1


def test_pending_research_uses_one_summary_for_all_symbols(runtime, monkeypatch):
    value, session, now = runtime
    calls = []

    def coverage(at, **kwargs):
        calls.append((at, kwargs))
        return {symbol: session.close for symbol in value.config.symbols}

    monkeypatch.setattr(value.evidence, "market_watermarks", coverage)
    assert SessionService._post_research_ready(value, session, now)
    assert calls == [(now, {"event_type": "bar", "after": session.open, "through": session.close})]
    assert not SessionService._post_research_ready(value, None, now)
