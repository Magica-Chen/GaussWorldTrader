"""Shared evidence clocks, durable versioned news and immutable snapshot access."""

from __future__ import annotations

from datetime import timedelta, datetime, timezone
from decimal import Decimal
from .models import DataContext, DataProfile, MarketEvent, NewsEvent, ResearchSnapshot
from .store import digest, utc_json_time


MARKET_READ_LIMIT = 100000


def _utc_key(stamp):
    if stamp.utcoffset() is None:
        raise ValueError("market observation time must be timezone aware")
    return stamp.astimezone(timezone.utc).replace(tzinfo=None).isoformat(timespec="microseconds")


class EvidenceClock:
    def __init__(self, profile, boundary_buffer=2):
        self.profile = DataProfile(profile)
        self.boundary_buffer = boundary_buffer

    @property
    def delay_seconds(self):
        return 900 if self.profile == DataProfile.FREE_DELAYED else 0

    def signal_as_of(self, wall_time):
        return wall_time - timedelta(
            seconds=self.delay_seconds + (self.boundary_buffer if self.delay_seconds else 0)
        )

    safe_request_end = signal_as_of

    def eligible(self, event, wall_time, signal_as_of=None):
        cutoff = min(signal_as_of or self.signal_as_of(wall_time), self.signal_as_of(wall_time))
        effective = (
            event.effective_event_time if isinstance(event, MarketEvent) else event.updated_at
        )
        return (
            effective <= cutoff
            and event.received_at <= wall_time
            and event.available_at <= wall_time
            and (not isinstance(event, MarketEvent) or event.complete)
            # Current IEX is an explicitly selected operational venue quote. It
            # never becomes consolidated strategy evidence, even after aging.
            and (not isinstance(event, MarketEvent) or event.feed != "iex")
        )

    def additional_lag(self, event, wall_time):
        return max(0, (wall_time - event.effective_event_time).total_seconds() - self.delay_seconds)


class EvidenceService:
    def __init__(self, store, config, scope):
        self.store, self.config, self.scope = store, config, scope
        self.clock = EvidenceClock(config.data_profile, config.entitlement_boundary_buffer)

    def ingest_market(self, event):
        event = MarketEvent.model_validate(event)
        identity = [
            event.source,
            event.symbol,
            event.source_version,
            event.feed,
            event.event_type,
            event.effective_event_time.isoformat(),
            event.price,
            event.open_price,
            event.high_price,
            event.low_price,
            event.volume,
            event.bid,
            event.ask,
            event.bid_size,
            event.ask_size,
            event.complete,
            event.quality_class,
        ]
        if event.event_type == "quote":
            # Poll receipt timestamps are not quote revisions. Preserve the first
            # observed availability while retaining changed prices/sizes at the
            # same exchange timestamp as distinct corrections in this account.
            identity[2] = None
            identity.insert(0, self.scope)
        key = digest(identity)
        with self.store.transaction():
            if self.store.get("market_events", key):
                return key
            event = event.model_copy(update={"id": key})
            self.store.put("market_events", event, self.scope)
        return key

    def ingest_news(self, event):
        event = NewsEvent.model_validate(event)
        key = digest([event.provider, event.article_id, event.source_version, event.content_hash])
        if self.store.get("news_versions", key):
            return key
        event = event.model_copy(update={"id": key})
        with self.store.transaction():
            self.store.put("news_versions", event, self.scope)
            self.store.emit("news_received", event.model_dump(mode="json"), self.scope, key)
        return key

    def _market_query(self, now, symbol=None, event_type=None, *, after=None, through=None):
        """Filter inside SQLite without expanding the existing global history window.

        Resolve the sequence boundary and select eligible rows in one statement,
        so another ledger connection cannot change the window partway through a read.
        Only sequence numbers, rather than all JSON bodies, enter the boundary scan.
        """
        # High-volume operational quotes must not evict delayed historical bars
        # from the bounded strategy read before clock eligibility is evaluated.
        query = (
            "FROM records WHERE kind='market_events' AND scope=:scope "
            "AND json_extract(body, '$.feed') != 'iex' "
            "AND sequence >= coalesce((SELECT sequence FROM records "
            "WHERE kind='market_events' AND scope=:scope "
            "AND json_extract(body, '$.feed') != 'iex' "
            "ORDER BY sequence DESC LIMIT 1 OFFSET :window_offset), 0) "
            f"AND {utc_json_time('effective_event_time')}<=:cutoff "
            f"AND {utc_json_time('available_at')}<=:now "
            f"AND {utc_json_time('received_at')}<=:now "
            "AND coalesce(json_extract(body, '$.complete'), 1)=1 "
        )
        cutoff = self.clock.signal_as_of(now)
        if through is not None:
            cutoff = min(cutoff, through)
        args = {
            "scope": self.scope,
            "window_offset": MARKET_READ_LIMIT - 1,
            "cutoff": _utc_key(cutoff),
            "now": _utc_key(now),
        }
        if symbol is not None:
            query += "AND json_extract(body, '$.symbol')=:symbol "
            args["symbol"] = symbol
        if event_type is not None:
            query += "AND json_extract(body, '$.event_type')=:event_type "
            args["event_type"] = event_type
        if after is not None:
            query += f"AND {utc_json_time('effective_event_time')}>:after "
            args["after"] = _utc_key(after)
        return query, args

    def market(self, now, symbol=None, event_type=None):
        query, args = self._market_query(now, symbol, event_type)
        latest = {}
        with self.store.lock:
            cursor = self.store.db.execute(
                "SELECT body " + query
                + f"ORDER BY {utc_json_time('available_at')}, "
                "json_extract(body, '$.source_version'), sequence DESC",
                args,
            )
            try:
                # Stream matching rows only. The old stable revision sort used
                # descending insertion order for ties; preserve that order exactly.
                for row in cursor:
                    event = MarketEvent.model_validate_json(row["body"])
                    latest[(event.symbol, event.event_type, event.effective_event_time)] = event
            finally:
                cursor.close()
        return sorted(latest.values(), key=lambda e: e.effective_event_time)

    def market_watermarks(
        self,
        now: datetime,
        *,
        event_type: str | None = None,
        after: datetime | None = None,
        through: datetime | None = None,
    ) -> dict[str, datetime]:
        """Eligible per-symbol event times without materializing market records.

        Revisions share their symbol and event timestamp, so selecting the maximum
        timestamp does not require constructing or resolving their full models.
        ``after`` is exclusive and ``through`` is inclusive.
        """
        query, args = self._market_query(now, event_type=event_type, after=after, through=through)
        with self.store.lock:
            cursor = self.store.db.execute(
                "SELECT json_extract(body, '$.symbol') AS symbol, "
                f"max({utc_json_time('effective_event_time')}) AS watermark "
                + query + "GROUP BY json_extract(body, '$.symbol')",
                args,
            )
            try:
                return {
                    row["symbol"]: datetime.fromisoformat(row["watermark"]).replace(
                        tzinfo=timezone.utc
                    )
                    for row in cursor
                }
            finally:
                cursor.close()

    def news(self, now, *, safety=False):
        events = [
            NewsEvent.model_validate(row)
            for row in self.store.list("news_versions", self.scope, 100000)
        ]
        eligible = [
            e
            for e in events
            if (e.available_at <= now and e.received_at <= now)
            and (safety or self.clock.eligible(e, now))
        ]
        latest = {}
        for event in sorted(eligible, key=lambda e: (e.updated_at, e.available_at)):
            latest[(event.provider, event.article_id)] = event
        return list(latest.values())

    def confirmation_market(self, now, symbol, *, sessions=()):
        """Current, complete bars from the selected venue, kept out of research snapshots."""
        feed = self.config.stock_confirmation_feed
        if feed is None:
            if self.config.stock_feed_policy == "auto":
                return []
            return self.market(now, symbol)
        import json

        # Only current-session observations can confirm an entry. Filtering by feed
        # before aggregation prevents a missing IEX minute being filled with SIP.
        session = next((s for s in sessions if s.open <= now <= s.close), None)
        if session is None:
            return []
        with self.store.lock:
            rows = self.store.db.execute(
                "SELECT body FROM records WHERE kind='market_events' AND scope=? "
                "AND json_extract(body, '$.symbol')=? AND json_extract(body, '$.feed')=? "
                "AND json_extract(body, '$.event_type')='bar' "
                f"AND {utc_json_time('effective_event_time')}>=? "
                "ORDER BY sequence DESC LIMIT 10000",
                (self.scope, symbol, feed,
                 session.open.replace(tzinfo=None).isoformat(timespec="microseconds")),
            ).fetchall()
        latest = {}
        for row in reversed(rows):
            event = MarketEvent.model_validate(json.loads(row["body"]))
            if (event.complete and event.quality_class == "genuine"
                    and event.received_at <= now and event.available_at <= now
                    and session.open < event.effective_event_time <= now
                    and event.interval_start is not None and event.interval_start >= session.open):
                key = (event.timeframe, event.effective_event_time)
                previous = latest.get(key)
                if previous is None or event.available_at >= previous.available_at:
                    latest[key] = event
        bars = completed_bars(latest.values(), self.config.signal_timeframe, (session,))
        minutes = {"1Min": 1, "5Min": 5, "15Min": 15, "1Hour": 60, "1Day": 390}
        max_age = minutes[self.config.signal_timeframe] * 60 + self.config.maximum_additional_lag_seconds
        if not bars or (now - bars[-1].effective_event_time).total_seconds() > max_age:
            return []
        return bars

    def blockers(self, symbol, now):
        return tuple(
            e.id
            for e in self.news(now, safety=True)
            if e.blocking and (not e.symbols or symbol in e.symbols)
        )

    def context(self, now, symbols=()):
        return self._context(now, symbols, self.market_watermarks(now))

    def _context(self, now, symbols, watermarks):
        missing = [s for s in symbols if s not in watermarks]
        stale = [
            s
            for s in symbols
            if s in watermarks
            and (self.clock.signal_as_of(now) - watermarks[s]).total_seconds()
            > self.config.maximum_additional_lag_seconds
        ]
        blockers = tuple(
            [f"MISSING_SYMBOL:{s}" for s in missing] + [f"ADDITIONAL_LAG:{s}" for s in stale]
        )
        return DataContext(
            created_at=now,
            data_profile=self.config.data_profile,
            data_policy_version=self.config.data_policy_version,
            wall_time=now,
            signal_as_of=self.clock.signal_as_of(now),
            configured_delay_seconds=self.clock.delay_seconds,
            watermarks=tuple(sorted(watermarks.items())),
            complete=not blockers,
            execution_ready=False,
            blockers=blockers,
        )

    def freeze(self, session_id, account, now, approvals=(), *, market_cutoff=None):
        market = self.market(now)
        watermarks = {}
        for event in market:
            watermarks[event.symbol] = max(
                watermarks.get(event.symbol, event.effective_event_time), event.effective_event_time
            )
        context = self._context(now, self.config.symbols, watermarks)
        from .models import TradingSession

        sessions = tuple(
            TradingSession.model_validate(row) for row in self.store.list("sessions", self.scope)
        )
        news = self.news(now)
        if market_cutoff is not None:
            cutoff = min(market_cutoff, context.signal_as_of)
            market = [event for event in market if event.effective_event_time <= cutoff
                      and any(session.open < event.effective_event_time <= session.close
                              and (event.interval_start is None or event.interval_start >= session.open)
                              for session in sessions)]
            news = [event for event in news if max(event.published_at, event.updated_at) <= cutoff]
            watermarks = {}
            for event in market:
                watermarks[event.symbol] = max(watermarks.get(event.symbol, event.effective_event_time),
                                               event.effective_event_time)
            context = context.model_copy(update={"signal_as_of": cutoff,
                                                 "watermarks": tuple(sorted(watermarks.items()))})
        evidence_ids = tuple(e.id for e in market)
        news_ids = tuple(e.id for e in news)
        manifest = [
            evidence_ids,
            news_ids,
            account.id,
            context.model_dump(mode="json"),
            tuple(a.id for a in approvals),
        ]
        manifest.extend(
            [
                self.config.signal_timeframe,
                [session.model_dump(mode="json") for session in sessions],
            ]
        )
        snapshot = ResearchSnapshot(
            created_at=now,
            target_session_id=session_id,
            account_profile_id=account.id,
            signal_timeframe=self.config.signal_timeframe,
            trading_sessions=sessions,
            data_context=context,
            evidence_ids=evidence_ids,
            news_ids=news_ids,
            manifest_hash=digest(manifest),
            strategy_approval_ids=tuple(a.id for a in approvals),
        )
        self.store.put("snapshots", snapshot, self.scope)
        return snapshot

    def current_quote(self, symbol, now, feed, max_age=5):
        if max_age < 0:
            return None
        if now.utcoffset() is None:
            raise ValueError("quote observation time must be timezone aware")
        now = now.astimezone(timezone.utc)
        upper = now.replace(tzinfo=None).isoformat(timespec="microseconds")
        lower = (now - timedelta(seconds=max_age)).replace(tzinfo=None).isoformat(
            timespec="microseconds"
        )
        event_time = utc_json_time("effective_event_time")
        with self.store.lock:
            row = self.store.db.execute(
                "SELECT body FROM records WHERE scope=? AND kind='market_events' "
                "AND json_extract(body, '$.event_type')='quote' "
                "AND json_extract(body, '$.symbol')=? AND json_extract(body, '$.feed')=? "
                f"AND {event_time}>=? AND {event_time}<=? "
                f"AND {utc_json_time('available_at')}<=? "
                f"AND {utc_json_time('received_at')}<=? "
                "AND json_extract(body, '$.quality_class')='genuine' "
                "AND json_extract(body, '$.complete')=1 "
                "AND CAST(json_extract(body, '$.bid') AS REAL)>0 "
                "AND CAST(json_extract(body, '$.ask') AS REAL)>=CAST(json_extract(body, '$.bid') AS REAL) "
                f"ORDER BY {event_time} DESC, sequence DESC LIMIT 1",
                (self.scope, symbol, feed, lower, upper, upper, upper),
            ).fetchone()
        return MarketEvent.model_validate_json(row["body"]) if row else None


class SnapshotDataReader:
    """Validate every manifest member, optionally retaining only prompt-sized evidence.

    Strategy readers keep serialized copies of the complete snapshot and parse
    only requested symbols. Bounded research readers still check all members
    against the evidence clock before discarding older events. Neither retains
    a database connection or reads later ledger revisions.
    """

    def __init__(
        self, store, snapshot, *, market_limit_per_symbol=None, news_limit=None, symbols=()
    ):
        from heapq import heappush, heappushpop

        if any(limit is not None and limit < 1 for limit in (market_limit_per_symbol, news_limit)):
            raise ValueError("snapshot evidence limits must be positive")
        self.snapshot = ResearchSnapshot.model_validate(snapshot)
        expected = digest(
            [
                self.snapshot.evidence_ids,
                self.snapshot.news_ids,
                self.snapshot.account_profile_id,
                self.snapshot.data_context.model_dump(mode="json"),
                self.snapshot.strategy_approval_ids,
                self.snapshot.signal_timeframe,
                [session.model_dump(mode="json") for session in self.snapshot.trading_sessions],
            ]
        )
        if expected != self.snapshot.manifest_hash:
            raise ValueError("snapshot manifest hash mismatch")
        clock = EvidenceClock(self.snapshot.data_context.data_profile, 0)

        def validate_clock(event):
            if not clock.eligible(
                event, self.snapshot.data_context.wall_time, self.snapshot.data_context.signal_as_of
            ):
                raise ValueError("snapshot contains ineligible future evidence")

        def retain(heap, event, index, field, limit):
            # Match the existing prompt's stable JSON timestamp ordering, including
            # equal-time revisions in manifest order, without dumping entire events.
            key = event.model_dump(mode="json", include={field})[field]
            entry = (key, index, event)
            if len(heap) < limit:
                heappush(heap, entry)
            else:
                heappushpop(heap, entry)

        market = []
        grouped = {}
        self._market_indices = {}
        self._market_serialized = market_limit_per_symbol is None
        self._news_serialized = news_limit is None
        selected_symbols = set(symbols)
        for index, key in enumerate(self.snapshot.evidence_ids):
            event = MarketEvent.model_validate(store.get("market_events", key))
            validate_clock(event)
            if selected_symbols and event.symbol not in selected_symbols:
                continue
            if market_limit_per_symbol is None:
                self._market_indices.setdefault(event.symbol, []).append(len(market))
                market.append(event.model_dump_json())
            else:
                retain(
                    grouped.setdefault(event.symbol, []),
                    event,
                    index,
                    "effective_event_time",
                    market_limit_per_symbol,
                )
        self._market = (
            tuple(market)
            if market_limit_per_symbol is None
            else tuple(entry[2] for heap in grouped.values() for entry in sorted(heap))
        )
        news = []
        for index, key in enumerate(self.snapshot.news_ids):
            event = NewsEvent.model_validate(store.get("news_versions", key))
            validate_clock(event)
            if news_limit is None:
                news.append(event.model_dump_json())
            else:
                retain(news, event, index, "available_at", news_limit)
        self._news = (
            tuple(news) if news_limit is None else tuple(entry[2] for entry in sorted(news))
        )

    def market(self, symbol=None):
        if self._market_serialized:
            values = (
                self._market
                if symbol is None
                else (self._market[index] for index in self._market_indices.get(symbol, ()))
            )
            return tuple(MarketEvent.model_validate_json(value) for value in values)
        return tuple(e for e in self._market if symbol is None or e.symbol == symbol)

    def news(self, symbol=None):
        events = (
            (NewsEvent.model_validate_json(value) for value in self._news)
            if self._news_serialized
            else self._news
        )
        return tuple(e for e in events if symbol is None or not e.symbols or symbol in e.symbols)

    def fundamentals(self, symbol):
        return {
            "available": False,
            "reason": "No point-in-time fundamental dataset in this snapshot.",
        }

    def bars(self, symbol):
        import pandas as pd

        observations = completed_bars(
            self.market(symbol), self.snapshot.signal_timeframe, self.snapshot.trading_sessions
        )
        rows = [
            {
                "timestamp": e.effective_event_time,
                "open": float(e.open_price),
                "high": float(e.high_price),
                "low": float(e.low_price),
                "close": float(e.price),
                "volume": float(e.volume),
            }
            for e in observations
            if e.event_type == "bar"
            and e.price
            and e.open_price is not None
            and e.high_price is not None
            and e.low_price is not None
        ]
        return pd.DataFrame(rows).set_index("timestamp") if rows else pd.DataFrame()


def evaluate_rules(
    rules, observations, now, *, blocking=False, valid_from=None, expires_at=None, sessions=()
):
    for rule in rules:
        if rule.rule_type == "no_blocking_event":
            if blocking:
                return False
        elif rule.rule_type == "time_in_window":
            if valid_from is None or expires_at is None or not valid_from <= now < expires_at:
                return False
        elif rule.rule_type == "spread_within_limit":
            quotes = [e for e in observations if e.bid is not None and e.ask is not None]
            if not quotes or rule.value is None or quotes[-1].ask - quotes[-1].bid > rule.value:
                return False
        else:
            rule_observations = (
                completed_bars(observations, rule.timeframe, sessions)
                if rule.rule_type == "completed_bar_condition"
                else observations
            )
            values = [
                e.price
                for e in rule_observations
                if e.price is not None
                and (
                    rule.rule_type != "completed_bar_condition"
                    or (e.event_type == "bar" and e.complete)
                )
            ]
            if not values or rule.value is None:
                return False
            last = values[-1]
            conditions = {
                "above": last > rule.value,
                "below": last < rule.value,
                "lte": last <= rule.value,
                "crosses_above": len(values) > 1 and values[-2] <= rule.value < last,
                "crosses_below": len(values) > 1 and values[-2] >= rule.value > last,
            }
            if not conditions[rule.operator]:
                return False
    return bool(rules)


def completed_bars(events, timeframe="1Min", sessions=()):
    """Aggregate only full source intervals; exchange calendars anchor regular-session bars.

    Every required minute must be present. A final partial hour may complete at a
    verified early close; daily bars require the full actual regular session.
    """
    minutes = {"1Min": 1, "5Min": 5, "15Min": 15, "1Hour": 60}
    bars = [e for e in events if e.event_type == "bar" and e.complete]
    if timeframe == "1Min":
        return sorted(
            (e for e in bars if e.timeframe == "1Min"), key=lambda e: e.effective_event_time
        )
    groups = {}
    for event in bars:
        if event.timeframe == timeframe:
            groups[(event.symbol, event.effective_event_time)] = ("native", event)
            continue
        if event.timeframe != "1Min":
            continue
        session = next(
            (s for s in sessions if s.open < event.effective_event_time <= s.close), None
        )
        if timeframe == "1Day":
            if session is None:
                continue
            start, end = session.open, session.close
        else:
            width = timedelta(minutes=minutes[timeframe])
            if session:
                elapsed = (event.effective_event_time - session.open).total_seconds() - 0.000001
                start = session.open + int(elapsed // width.total_seconds()) * width
                end = min(start + width, session.close)
            else:
                timestamp = event.effective_event_time.timestamp() - 0.000001
                start = datetime.fromtimestamp(
                    int(timestamp // width.total_seconds()) * width.total_seconds(), timezone.utc
                )
                end = start + width
        key = (event.symbol, end)
        if key not in groups:
            groups[key] = (start, [])
        if groups[key][0] != "native":
            groups[key][1].append(event)
    result = []
    for (symbol, end), (start, items) in groups.items():
        if start == "native":
            result.append(items)
            continue
        by_end = {event.effective_event_time: event for event in items}
        expected = int((end - start).total_seconds() // 60)
        required = [start + timedelta(minutes=i) for i in range(1, expected + 1)]
        if not expected or any(stamp not in by_end for stamp in required):
            continue
        ordered = [by_end[stamp] for stamp in required]
        if any(
            e.price is None or e.open_price is None or e.high_price is None or e.low_price is None
            for e in ordered
        ):
            continue
        first, last = ordered[0], ordered[-1]
        result.append(
            MarketEvent(
                id=digest([e.id for e in ordered]),
                symbol=symbol,
                source=first.source,
                source_version=digest([e.source_version for e in ordered]),
                event_type="bar",
                timeframe=timeframe,
                effective_event_time=end,
                interval_start=start,
                received_at=max(e.received_at for e in ordered),
                available_at=max(e.available_at for e in ordered),
                feed=first.feed,
                quality_class=first.quality_class,
                price=last.price,
                open_price=first.open_price,
                high_price=max(e.high_price for e in ordered),
                low_price=min(e.low_price for e in ordered),
                volume=sum((e.volume for e in ordered), Decimal("0")),
            )
        )
    return sorted(result, key=lambda e: e.effective_event_time)
