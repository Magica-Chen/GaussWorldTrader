#!/usr/bin/env python3
"""
Simple CLI entry point for Gauss World Trader.
"""
from __future__ import annotations

import os
from datetime import timedelta
from pathlib import Path

import typer

app = typer.Typer(
    add_completion=False, no_args_is_help=True,
    help="Gauss World Trader · Research, backtest, and supervise your market strategies.",
    epilog="Start with list-strategies. Use session --help for the persistent service.",
    rich_markup_mode="rich",
)


from src.runtime.cli import app as session_app

app.add_typer(session_app, name="session")


@app.callback()
def load_legacy_modules(ctx: typer.Context):
    """Keep session operations independent from legacy broker and numerical dependencies."""
    if ctx.invoked_subcommand == "session":
        return
    global AccountManager, Backtester, AlpacaDataProvider, get_alpaca_base_url
    global get_strategy_registry, ExecutionEngine, TradingStockEngine, now_et, WatchlistManager
    from src.account.account_manager import AccountManager
    from src.backtest import Backtester
    from src.data import AlpacaDataProvider
    from src.settings import get_alpaca_base_url
    from src.strategy import get_strategy_registry
    from src.trade.engine import ExecutionEngine, TradingStockEngine
    from src.utils.timezone_utils import now_et
    from src.watchlist import WatchlistManager


def _configure_numba_cache() -> None:
    if os.getenv("NUMBA_CACHE_DIR"):
        return
    cache_dir = Path("/tmp/gaussworldtrader-numba-cache")
    cache_dir.mkdir(parents=True, exist_ok=True)
    os.environ["NUMBA_CACHE_DIR"] = str(cache_dir)


def _load_symbols(symbols: list[str] | None) -> list[str]:
    if symbols:
        return [s.upper() for s in symbols]
    watchlist_path = Path("watchlist.json")
    if watchlist_path.exists():
        manager = WatchlistManager()
        return [s.upper() for s in manager.get_watchlist(asset_type="stock")]
    return ["AAPL", "MSFT", "GOOGL"]


def _parse_quantity_overrides(entries: list[str]) -> dict[str, float]:
    overrides: dict[str, float] = {}
    for entry in entries:
        if not entry or "=" not in entry:
            continue
        symbol, qty = entry.split("=", 1)
        symbol = symbol.strip().upper()
        try:
            overrides[symbol] = float(qty.strip())
        except ValueError:
            continue
    return overrides


def _coerce_param_value(value: str):
    text = value.strip()
    lowered = text.lower()
    if lowered in {"true", "false"}:
        return lowered == "true"
    if lowered in {"none", "null"}:
        return None
    try:
        if "." not in text and "e" not in lowered:
            return int(text)
        return float(text)
    except ValueError:
        return text


def _parse_strategy_params(entries: list[str]) -> dict[str, object]:
    params: dict[str, object] = {}
    for entry in entries:
        if not entry or "=" not in entry:
            continue
        key, raw_value = entry.split("=", 1)
        key = key.strip()
        if not key:
            continue
        params[key] = _coerce_param_value(raw_value)
    return params


def _print_backtest_results(results: dict[str, object]) -> None:
    from rich.text import Text
    from src.utils.branding import banner, make_console, table

    console = make_console()
    banner(console, "Backtest results", "Historical strategy evaluation")
    for title, values in [("Backtest summary", results.get("summary", results)),
                          ("Benchmark", results.get("benchmark"))]:
        if isinstance(values, dict):
            report = table(title, "Metric", "Value")
            for key, value in values.items():
                report.add_row(Text(str(key)), Text(str(value)))
            console.print(report)
    splits = results.get("split_summaries")
    if isinstance(splits, list):
        report = table("Walk-forward splits", "Split", "Return (%)", "Sharpe", "Max drawdown (%)")
        for split in splits:
            report.add_row(*(Text(str(split.get(key, "—"))) for key in
                             ["split", "total_return_percentage", "sharpe_ratio", "max_drawdown_percentage"]))
        console.print(report)


@app.command("list-strategies")
def list_strategies(dashboard_only: bool = False) -> None:
    """List available strategies."""
    registry = get_strategy_registry()
    strategies = registry.list_strategies(dashboard_only=dashboard_only)
    from rich.text import Text
    from src.utils.branding import banner, make_console, table

    console = make_console()
    banner(console, "Strategy library", "Stocks / Crypto / Options")
    listing = table("Registered strategies", "Strategy", "Identifier", "Asset", "Interface")
    for strategy in strategies:
        meta = registry.get_meta(strategy)
        listing.add_row(
            Text(meta.label), Text(strategy), Text(meta.asset_type.title()),
            "Dashboard + CLI" if meta.visible_in_dashboard else "CLI / session",
        )
    console.print(listing)
    console.print(f"{len(strategies)} strategies · Inspect signals with run-strategy --help", style="dim")


@app.command("account-info")
def account_info() -> None:
    """Show account information."""
    engine = TradingStockEngine()
    info = engine.get_account_info()
    if not info:
        raise typer.Exit(1)
    from rich.text import Text
    from src.utils.branding import make_console, table

    report = table("Account overview", "Field", "Value")
    for key, value in info.items():
        report.add_row(Text(str(key)), Text(str(value)))
    make_console().print(report)


@app.command("run-strategy")
def run_strategy(
    strategy: str = typer.Option("momentum", help="Strategy name"),
    symbols: list[str] | None = typer.Argument(None, help="Symbols to run"),
    days: int = typer.Option(60, help="Lookback window in days"),
    execute: bool = typer.Option(False, help="Place orders for signals"),
    order_type: str = typer.Option(
        "auto",
        help="Order type: auto, market, or limit",
    ),
    allow_sell_to_open: bool = typer.Option(
        False,
        help="Allow sell-to-open (shorting) when account supports it",
    ),
    quantity: list[str] | None = typer.Option(
        None,
        "--quantity",
        "-q",
        help="Per-symbol quantity override, e.g. AAPL=10",
    ),
    strategy_param: list[str] | None = typer.Option(
        None,
        "--strategy-param",
        "-p",
        help="Strategy param override, e.g. risk_pct=0.03",
    ),
) -> None:
    """Run a strategy on recent data and print signals."""
    registry = get_strategy_registry()
    symbols_list = _load_symbols(symbols)
    strategy_params = _parse_strategy_params(strategy_param or [])
    evaluation_time = now_et()

    provider = AlpacaDataProvider()
    start_date = evaluation_time - timedelta(days=days)

    historical_data = {}
    current_prices = {}
    current_data = {}

    for symbol in symbols_list:
        data = provider.get_bars(symbol, "1Day", start_date)
        if data.empty:
            print(f"No data for {symbol}")
            continue
        historical_data[symbol] = data
        current_prices[symbol] = float(data["close"].iloc[-1])
        current_data[symbol] = {
            "open": float(data["open"].iloc[-1]),
            "high": float(data["high"].iloc[-1]),
            "low": float(data["low"].iloc[-1]),
            "close": float(data["close"].iloc[-1]),
            "volume": float(data["volume"].iloc[-1]),
        }

    if not historical_data:
        raise typer.Exit(1)

    try:
        strategy_instance = registry.create(strategy, strategy_params or None)
    except KeyError as exc:
        print(exc)
        raise typer.Exit(1) from exc
    qty_overrides = _parse_quantity_overrides(quantity or [])
    order_type = order_type.lower().strip()
    if order_type not in {"auto", "market", "limit"}:
        print("order-type must be one of: auto, market, limit")
        raise typer.Exit(1)

    account_manager = AccountManager(base_url=get_alpaca_base_url())
    account_config = account_manager.get_account_configurations()
    fractional_enabled = bool(account_config.get("fractional_trading", False))

    engine = TradingStockEngine(allow_fractional=fractional_enabled)
    executor = ExecutionEngine(
        trading_engine=engine,
        asset_type="stock",
        allow_sell_to_open=allow_sell_to_open,
        order_type=order_type,
        execute=execute,
        account_manager=account_manager,
    )
    context = executor.load_context()
    positions = {p.get("symbol"): p for p in engine.get_current_positions()}

    risk_pct = float(strategy_instance.params.get("risk_pct", 0.05))
    decisions = []

    for symbol in symbols_list:
        price = current_prices.get(symbol)
        data = historical_data.get(symbol)
        if price is None or data is None:
            continue
        snapshot = strategy_instance.get_signal(
            symbol=symbol,
            current_date=evaluation_time,
            current_price=price,
            current_data=current_data.get(symbol, {}),
            historical_data=data,
            portfolio=None,
        )
        if snapshot is None:
            continue
        plan = strategy_instance.get_action_plan(snapshot, price, evaluation_time)
        if not plan or plan.action == "HOLD":
            continue
        decision = executor.build_decision(
            action_plan=plan,
            context=context,
            position=positions.get(symbol, {"qty": 0.0, "side": "flat"}),
            risk_pct=risk_pct,
            current_price=price,
            override_qty=qty_overrides.get(symbol),
            order_pref=order_type,
        )
        if decision is None:
            continue
        decisions.append(decision)

    if not decisions:
        print("No actionable decisions.")
        return

    print("Decisions:")
    for decision in decisions:
        print(decision)

    for decision in decisions:
        executor.execute_decision(decision)


@app.command("backtest")
def backtest(
    strategy: str = typer.Option("momentum", help="Strategy name"),
    symbols: list[str] | None = typer.Argument(None, help="Symbols to backtest"),
    days: int = typer.Option(365, help="Backtest window"),
    initial_cash: float = typer.Option(100000, help="Initial cash"),
    walk_forward: bool = typer.Option(False, help="Run walk-forward evaluation"),
    splits: int = typer.Option(5, help="Walk-forward splits"),
    benchmark: str | None = typer.Option(
        None,
        help="Optional benchmark symbol for buy-and-hold comparison",
    ),
    strategy_param: list[str] | None = typer.Option(
        None,
        "--strategy-param",
        "-p",
        help="Strategy param override, e.g. mode=fast",
    ),
) -> None:
    """Run a simple backtest."""
    registry = get_strategy_registry()
    symbols_list = _load_symbols(symbols)
    strategy_params = _parse_strategy_params(strategy_param or [])
    if strategy == "multi_agent" and "mode" not in strategy_params:
        strategy_params["mode"] = "fast"
    benchmark_symbol = benchmark.upper() if benchmark else None

    provider = AlpacaDataProvider()
    start_date = now_et() - timedelta(days=days)

    backtester = Backtester(initial_cash=initial_cash, commission=0.01)
    fetch_symbols = list(symbols_list)
    if benchmark_symbol and benchmark_symbol not in fetch_symbols:
        fetch_symbols.append(benchmark_symbol)
    for symbol in fetch_symbols:
        data = provider.get_bars(symbol, "1Day", start_date)
        if data.empty:
            print(f"No data for {symbol}")
            continue
        backtester.add_data(symbol, data)

    try:
        strategy_instance = registry.create(strategy, strategy_params or None)
    except KeyError as exc:
        print(exc)
        raise typer.Exit(1) from exc

    def strategy_func(current_date, current_prices, current_data, historical_data, portfolio):
        return strategy_instance.generate_signals(
            current_date, current_prices, current_data, historical_data, portfolio
        )

    if walk_forward:
        results = backtester.run_walk_forward(
            strategy_func,
            splits=splits,
            symbols=symbols_list,
            benchmark_symbol=benchmark_symbol,
            strategy=strategy_instance,
        )
    else:
        results = backtester.run_backtest(
            strategy_func,
            symbols=symbols_list,
            benchmark_symbol=benchmark_symbol,
            strategy=strategy_instance,
        )
    if not results:
        print("Backtest produced no results.")
        return

    _print_backtest_results(results)


EARNINGS_TAG = "earnings-"


def _earnings_account(account: str):
    """Return (trading client, order engine or None); only paper gets an order engine."""
    if account == "paper":
        from src.trade.engine import TradingOptionEngine

        engine = TradingOptionEngine()
        if not engine.paper_trading:
            raise RuntimeError("Default ALPACA_* credentials are not a paper account")
        return engine.api, engine
    from alpaca.trading.client import TradingClient
    from src.settings import get_alpaca_live_credentials

    live = get_alpaca_live_credentials()
    return TradingClient(
        live.api_key, live.secret_key, paper=False, url_override=live.base_url
    ), None


def _earnings_orders(client, status: str) -> list:
    """Orders created by earlier earnings-plan runs (tagged entries and their leg exits)."""
    from alpaca.trading.requests import GetOrdersRequest

    request = GetOrdersRequest(
        status=status, nested=True, limit=500, after=now_et() - timedelta(days=45)
    )
    orders = client.get_orders(request)
    tagged = [o for o in orders if (o.client_order_id or "").startswith(EARNINGS_TAG)]
    owned = {leg.symbol for order in tagged for leg in order.legs or []}
    return tagged + [o for o in orders if o.symbol in owned and o not in tagged]


def _execute_earnings_plan(engine, strategy, plan, quantities, budget, pay_spread) -> None:
    """Cancel stale strategy orders, sell flagged legs at the bid, buy entries near mid."""
    from alpaca.trading.enums import OrderSide, PositionIntent
    from alpaca.trading.requests import OptionLegRequest

    for order in _earnings_orders(engine.api, "open"):
        engine.cancel_order(str(order.id))
    for item in plan["exits"]:
        if not item["action"].startswith("SELL"):
            continue
        for leg in item["legs"]:
            bid = strategy.provider.get_option_latest_quote(leg)["bid_price"]
            if bid <= 0:
                print(f"EXIT {leg}: no bid, left to expire")
                continue
            engine.place_limit_order(leg, quantities[leg], bid, side="sell")
            print(f"EXIT {leg}: sell {quantities[leg]:.0f} at {bid:.2f}")
    for item in plan["entries"]:
        limit = round(item["mid"] + pay_spread * (item["ask"] - item["mid"]), 2)
        qty = int(budget // (limit * 100))
        legs = [
            OptionLegRequest(
                symbol=item[kind], ratio_qty=1, side=OrderSide.BUY,
                position_intent=PositionIntent.BUY_TO_OPEN,
            )
            for kind in ("call", "put")
        ]
        tag = f"{EARNINGS_TAG}{item['symbol']}-{now_et():%Y%m%d%H%M%S}"
        engine.submit_mleg_limit_order(legs, qty, limit, client_order_id=tag)
        print(f"ENTRY {item['symbol']}: buy {qty} {item['kind']} at {limit:.2f}")


@app.command("earnings-plan")
def earnings_plan(
    strategy_param: list[str] | None = typer.Option(
        None, "--strategy-param", "-p", help="Strategy param override, e.g. max_cost_pct=0.15",
    ),
    account: str = typer.Option("live", help="live (plan only) or paper"),
    capital: float | None = typer.Option(None, help="Capital the strategy may use"),
    execute: bool = typer.Option(False, help="Place the plan's orders (paper account only)"),
    pay_spread: float = typer.Option(0.0, help="Share of mid-to-ask paid on entries (0-1)"),
) -> None:
    """Print today's pre-earnings plan: exits, then entries. Orders only with --execute."""
    from rich.text import Text
    from src.utils.branding import banner, make_console, table

    client, engine = _earnings_account(account)
    if execute and engine is None:
        print("--execute is only available with --account paper")
        raise typer.Exit(1)
    owned = None
    if engine is not None:
        filled = [o for o in _earnings_orders(client, "all") if float(o.filled_qty or 0) > 0]
        owned = {leg.symbol for order in filled for leg in order.legs or []}
    equity = capital or float(client.get_account().portfolio_value)
    positions = []
    for position in client.get_all_positions():
        contract = AlpacaDataProvider._parse_option_symbol(position.symbol)
        if contract and (owned is None or position.symbol in owned):
            positions.append({
                "symbol": position.symbol,
                "underlying": contract["underlying_symbol"],
                "expiration": contract["expiration_date"],
                "cost_basis": float(position.cost_basis),
                "market_value": float(position.market_value),
                "qty": float(position.qty),
            })
    strategy = get_strategy_registry().create(
        "earnings_straddle", _parse_strategy_params(strategy_param or []) or None
    )
    plan = strategy.daily_plan(equity, positions)

    console = make_console()
    feeds = strategy.provider.get_data_feed_info()["feed_description"]
    mode = "placing orders" if execute else "no orders"
    banner(console, "Earnings straddle plan", f"{account} capital ${equity:,.2f} · {mode}")
    console.print(f"Data: {feeds}", style="dim")
    exits = table("Open positions", "Underlying", "Action", "P&L", "Value", "Why")
    for item in plan["exits"]:
        exits.add_row(
            Text(item["symbol"]), Text(item["action"]), f"{item['pnl_pct']:+.0%}",
            f"${item['value']:,.0f}", Text(item["reason"]),
        )
    console.print(exits)
    entries = table(
        "Entries for today's close (limit at mid)",
        "Underlying", "Report", "Structure", "Qty", "Mid", "Implied", "Past", "Sell by",
    )
    for item in plan["entries"]:
        entries.add_row(
            Text(item["symbol"]), Text(item["report"]),
            Text(f"{item['kind']} {item['call']} / {item['put']}"), str(item["contracts"]),
            f"${item['mid']:.2f}", f"{item['implied_move']:.1%}", f"{item['hist_move']:.1%}",
            Text(f"{item['exit_date']} close"),
        )
    console.print(entries)
    for item in plan["skipped"]:
        console.print(f"skip {item['symbol']}: {item['reason']}", style="dim")
    if execute:
        budget = equity * float(strategy.params["max_cost_pct"])
        quantities = {position["symbol"]: position["qty"] for position in positions}
        _execute_earnings_plan(engine, strategy, plan, quantities, budget, pay_spread)


@app.command("stream-market")
def stream_market(
    symbols: list[str] | None = typer.Option(
        None,
        "--symbols",
        "-s",
        help="Symbols to stream (repeatable or space-separated)",
    ),
    asset_type: str = typer.Option(
        "stock",
        "--asset-type",
        help="Asset type to stream: stock, crypto, or option",
    ),
    stream_type: str = typer.Option("trades", help="trades, quotes, or bars"),
    max_messages: int = typer.Option(0, help="Stop after N messages (0 = unlimited)"),
    raw: bool = typer.Option(False, help="Print raw stream payloads"),
) -> None:
    """Stream live market data from Alpaca (CLI only)."""
    provider = AlpacaDataProvider()
    symbols_list = _load_symbols(symbols)
    if len(symbols_list) > 30:
        print("Alpaca basic accounts support up to 30 symbols per websocket.")
        raise typer.Exit(1)

    asset_type = asset_type.strip().lower()
    if asset_type not in {"stock", "crypto", "option"}:
        print("asset-type must be one of: stock, crypto, option")
        raise typer.Exit(1)

    stream_type = stream_type.strip().lower()
    if stream_type not in {"trades", "quotes", "bars"}:
        print("stream-type must be one of: trades, quotes, bars")
        raise typer.Exit(1)

    if asset_type == "crypto":
        stream = provider.create_crypto_stream(raw_data=raw)
    elif asset_type == "option":
        stream = provider.create_option_stream(raw_data=raw)
    else:
        stream = provider.create_stock_stream(raw_data=raw)
    max_messages = max_messages if max_messages > 0 else None
    message_count = {"count": 0}

    def _get_field(data, attr: str, raw_key: str):
        if hasattr(data, attr):
            return getattr(data, attr)
        if isinstance(data, dict):
            return data.get(raw_key)
        return None

    def _maybe_stop() -> None:
        if max_messages and message_count["count"] >= max_messages:
            stream.stop()

    async def handle_trade(data) -> None:
        message_count["count"] += 1
        if raw:
            print(data, flush=True)
        else:
            symbol = _get_field(data, "symbol", "S")
            price = _get_field(data, "price", "p")
            size = _get_field(data, "size", "s")
            timestamp = _get_field(data, "timestamp", "t")
            exchange = _get_field(data, "exchange", "x")
            print(f"{symbol} trade {price} x{size} @ {timestamp} {exchange}", flush=True)
        _maybe_stop()

    async def handle_quote(data) -> None:
        message_count["count"] += 1
        if raw:
            print(data, flush=True)
        else:
            symbol = _get_field(data, "symbol", "S")
            bid_price = _get_field(data, "bid_price", "bp")
            bid_size = _get_field(data, "bid_size", "bs")
            ask_price = _get_field(data, "ask_price", "ap")
            ask_size = _get_field(data, "ask_size", "as")
            timestamp = _get_field(data, "timestamp", "t")
            print(
                f"{symbol} quote {bid_price}@{bid_size} / {ask_price}@{ask_size} @ {timestamp}",
                flush=True,
            )
        _maybe_stop()

    async def handle_bar(data) -> None:
        message_count["count"] += 1
        if raw:
            print(data, flush=True)
        else:
            symbol = _get_field(data, "symbol", "S")
            close = _get_field(data, "close", "c")
            volume = _get_field(data, "volume", "v")
            timestamp = _get_field(data, "timestamp", "t")
            print(f"{symbol} bar close={close} volume={volume} @ {timestamp}", flush=True)
        _maybe_stop()

    if stream_type == "trades":
        stream.subscribe_trades(handle_trade, *symbols_list)
    elif stream_type == "quotes":
        stream.subscribe_quotes(handle_quote, *symbols_list)
    else:
        stream.subscribe_bars(handle_bar, *symbols_list)

    print(
        f"Streaming {asset_type} {stream_type} for {', '.join(symbols_list)}. Ctrl+C to stop.",
        flush=True,
    )
    try:
        stream.run()
    except KeyboardInterrupt:
        stream.stop()


def main() -> None:
    _configure_numba_cache()
    app()


if __name__ == "__main__":
    main()
