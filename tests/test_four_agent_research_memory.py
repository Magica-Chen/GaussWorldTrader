"""Bounded research prompts must preserve the complete snapshot validation boundary."""

import json
from datetime import UTC, datetime, timedelta

import pytest

from src.llm.codex_cli import CodexResult
from src.runtime.evidence import EvidenceService, SnapshotDataReader
from src.runtime.models import AccountProfile, MarketEvent, NewsEvent, RuntimeConfig
from src.runtime.research import ResearchAnnotation, ResearchJobRunner
from src.runtime.store import Store, digest

NOW = datetime(2026, 9, 8, 20, 45, tzinfo=UTC)


def manifest(snapshot, **updates):
    snapshot = snapshot.model_copy(update=updates)
    value = [
        snapshot.evidence_ids,
        snapshot.news_ids,
        snapshot.account_profile_id,
        snapshot.data_context.model_dump(mode="json"),
        snapshot.strategy_approval_ids,
        snapshot.signal_timeframe,
        [session.model_dump(mode="json") for session in snapshot.trading_sessions],
    ]
    return snapshot.model_copy(update={"manifest_hash": digest(value)})


@pytest.fixture
def runtime(tmp_path):
    store = Store(tmp_path / "research-memory.sqlite3")
    config = RuntimeConfig(account_id="memory-fixture", research_backend="codex_cli")
    scope = "paper:" + config.account_id
    account = AccountProfile(
        account_id=config.account_id,
        environment="paper",
        equity="10000",
        cash="10000",
        buying_power="10000",
        currency="USD",
        mandate_id=config.policy.id,
        observed_at=NOW,
    )
    snapshot = EvidenceService(store, config, scope).freeze("fixture-session", account, NOW)
    market_ids, news_ids = [], []
    # Deliberately reverse time and include equal-time revisions: prompt selection
    # must preserve the previous stable ordering, not assume manifest chronology.
    with store.transaction():
        for symbol in ("QQQ", "SPY", "IWM"):
            for index in range(140):
                stamp = NOW - timedelta(days=1, minutes=index // 2)
                event = MarketEvent(
                    id=f"{symbol}:{index}",
                    symbol=symbol,
                    source="fixture",
                    source_version=str(index),
                    event_type="bar",
                    effective_event_time=stamp,
                    received_at=stamp,
                    available_at=stamp,
                    feed="sip",
                    quality_class="genuine",
                    price="100",
                )
                market_ids.append(store.put("market_events", event, scope))
        for index in range(45):
            stamp = NOW - timedelta(days=1, minutes=index // 2)
            event = NewsEvent(
                id=f"news:{index}",
                provider="fixture",
                article_id=str(index),
                source_version="1",
                published_at=stamp,
                updated_at=stamp,
                received_at=stamp,
                available_at=stamp,
                headline="Synthetic evidence",
                content_hash=str(index),
            )
            news_ids.append(store.put("news_versions", event, scope))
    snapshot = manifest(snapshot, evidence_ids=tuple(market_ids), news_ids=tuple(news_ids))
    yield store, config, scope, account, snapshot
    store.close()


def original_prompt_evidence(store, snapshot, symbols=()):
    grouped = {}
    for key in snapshot.evidence_ids:
        event = MarketEvent.model_validate(store.get("market_events", key)).model_dump(mode="json")
        if not symbols or event["symbol"] in symbols:
            grouped.setdefault(event["symbol"], []).append(event)
    market = [
        event
        for values in grouped.values()
        for event in sorted(values, key=lambda event: event["effective_event_time"])[-120:]
    ]
    news = [
        NewsEvent.model_validate(store.get("news_versions", key)).model_dump(mode="json")
        for key in snapshot.news_ids
    ]
    return market, sorted(news, key=lambda event: event["available_at"])[-40:]


@pytest.mark.parametrize("symbols", [(), ("SPY",)])
def test_prompt_matches_existing_selection_coverage_citations_and_cache(
    runtime, monkeypatch, symbols
):
    store, config, scope, account, snapshot = runtime
    expected_market, expected_news = original_prompt_evidence(store, snapshot, symbols)
    prompts = []

    def codex(prompt, **kwargs):
        payload = json.loads(prompt.rsplit("\n", 1)[1])
        prompts.append(payload)
        annotation = ResearchAnnotation(
            outcome="SUPPORT",
            summary="Fixture support.",
            source_ids=(payload["evidence"][0]["id"],),
            uncertainties=(),
            experiment_hypothesis=None,
        )
        return CodexResult(annotation.model_dump_json(), annotation, 20, 10)

    monkeypatch.setattr("src.llm.codex_cli.run_codex", codex)
    runner = ResearchJobRunner(store, config, scope, clock=lambda: NOW)
    context = {"symbols": list(symbols)}
    result = runner.run(snapshot, account, "PostGauss", "fixture-session", decision_context=context)
    cached = runner.run(snapshot, account, "PostGauss", "fixture-session", decision_context=context)
    assert result.state == "COMPLETED"
    assert cached.cached and cached.input_hash == result.input_hash
    assert len(prompts) == 1
    payload = prompts[0]
    assert payload["evidence"] == expected_market
    assert payload["news"] == expected_news
    assert payload["coverage"]["snapshot_market_events"] == 420
    assert payload["coverage"]["supplied_market_events"] == len(expected_market)
    assert set(payload["source_ids"]) == {item["id"] for item in expected_market + expected_news}


def test_discarded_snapshot_member_cannot_be_cited(runtime, monkeypatch):
    store, config, scope, account, snapshot = runtime

    def codex(*args, **kwargs):
        annotation = ResearchAnnotation(
            outcome="SUPPORT",
            summary="Fixture support.",
            source_ids=("IWM:139",),
            uncertainties=(),
            experiment_hypothesis=None,
        )
        return CodexResult(annotation.model_dump_json(), annotation, 20, 10)

    monkeypatch.setattr("src.llm.codex_cli.run_codex", codex)
    result = ResearchJobRunner(store, config, scope, clock=lambda: NOW).run(
        snapshot, account, "PostGauss", "fixture-session", decision_context={"symbols": ["SPY"]}
    )
    assert result.state == "FAILED"
    assert result.reasons == ("OUT_OF_SNAPSHOT_SOURCE",)


@pytest.mark.parametrize("kind", ["market_events", "news_versions"])
def test_discarded_ineligible_members_still_fail_full_snapshot_validation(runtime, kind):
    store, _, scope, _, snapshot = runtime
    key = "IWM:139" if kind == "market_events" else "news:44"
    row = store.get(kind, key)
    row.update(id="ineligible", received_at=(NOW + timedelta(seconds=1)).isoformat())
    store.put(kind, row, scope)
    field = "evidence_ids" if kind == "market_events" else "news_ids"
    snapshot = manifest(snapshot, **{field: (*getattr(snapshot, field), "ineligible")})
    with pytest.raises(ValueError, match="ineligible future evidence"):
        SnapshotDataReader(
            store, snapshot, market_limit_per_symbol=120, news_limit=40, symbols=("SPY",)
        )


def test_bounded_reader_checks_manifest_and_every_member(runtime, monkeypatch):
    store, _, _, _, snapshot = runtime
    reads = []
    original = store.get

    def get(kind, key):
        reads.append((kind, key))
        return original(kind, key)

    monkeypatch.setattr(store, "get", get)
    reader = SnapshotDataReader(
        store, snapshot, market_limit_per_symbol=120, news_limit=40, symbols=("SPY",)
    )
    assert len(reader.market()) == 120
    assert len(reader.news()) == 40
    assert len(reads) == 465
    with pytest.raises(ValueError, match="manifest hash mismatch"):
        SnapshotDataReader(
            store,
            snapshot.model_copy(update={"manifest_hash": "changed"}),
            market_limit_per_symbol=120,
            news_limit=40,
        )


def test_default_reader_keeps_serialized_frozen_evidence_and_interleaved_order(runtime):
    store, _, scope, _, snapshot = runtime
    identifiers = tuple(
        f"{symbol}:{index}" for index in range(140) for symbol in ("SPY", "IWM", "QQQ")
    )
    snapshot = manifest(snapshot, evidence_ids=identifiers)
    expected_market = [
        MarketEvent.model_validate(store.get("market_events", key)) for key in identifiers
    ]
    expected_news = [
        NewsEvent.model_validate(store.get("news_versions", key)) for key in snapshot.news_ids
    ]
    reader = SnapshotDataReader(store, snapshot)
    assert all(isinstance(value, str) for value in reader._market)
    assert all(isinstance(value, str) for value in reader._news)
    # A later revision must never enter this reader, even after the store closes.
    revision = expected_market[0].model_copy(
        update={"id": "new-revision", "source_version": "later"}
    )
    store.put("market_events", revision, scope)
    store.close()
    assert reader.market() == tuple(expected_market)
    assert reader.market("SPY") == tuple(
        event for event in expected_market if event.symbol == "SPY"
    )
    assert reader.market("UNKNOWN") == ()
    assert reader.news() == tuple(expected_news)
