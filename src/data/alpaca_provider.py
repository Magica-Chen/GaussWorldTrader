from datetime import date, datetime, timedelta
import logging
import re
from typing import List, Dict, Any, Optional

import pandas as pd
from src.settings import get_config, has_alpaca_credentials, is_paper_trading
from src.utils.timezone_utils import now_et

from alpaca.data.historical import (
    StockHistoricalDataClient,
    CryptoHistoricalDataClient,
    OptionHistoricalDataClient,
    NewsClient
)
from alpaca.data.live import (
    StockDataStream,
    CryptoDataStream,
    OptionDataStream,
    NewsDataStream
)
from alpaca.data.requests import (
    StockBarsRequest,
    StockLatestQuoteRequest,
    CryptoBarsRequest,
    CryptoLatestQuoteRequest,
    OptionBarsRequest,
    OptionLatestQuoteRequest,
    OptionChainRequest
)
from alpaca.data.enums import CryptoFeed, DataFeed, OptionsFeed
from alpaca.data.timeframe import TimeFrame, TimeFrameUnit
from alpaca.trading.client import TradingClient
from alpaca.trading.requests import GetPortfolioHistoryRequest
from alpaca.common.exceptions import APIError


class AlpacaDataProvider:
    """
    Modern Alpaca data provider using alpaca-py SDK with separate clients
    for stocks, options, and crypto data.
    """

    # Data-feed tier is a per-account property; probe once per process since
    # this provider is constructed ad hoc across the CLI, dashboard and engines.
    _pro_tier: Optional[bool] = None

    def __init__(self):
        if not has_alpaca_credentials():
            raise ValueError("Alpaca API credentials not configured")

        self.settings = get_config()
        # Initialize clients with API credentials
        self._init_clients()

        # Check account tier and available feeds
        self.account_info = self._get_account_info()
        if AlpacaDataProvider._pro_tier is None:
            AlpacaDataProvider._pro_tier = self._check_pro_tier()
        self.is_pro_tier = AlpacaDataProvider._pro_tier

        logging.info(f"Alpaca Provider initialized - Pro tier: {self.is_pro_tier}")
    
    def _init_clients(self):
        """Initialize all Alpaca clients"""
        api_key = self.settings.alpaca.api_key
        secret_key = self.settings.alpaca.secret_key or ""

        # Stock data clients
        self.stock_historical_client = StockHistoricalDataClient(
            api_key=api_key,
            secret_key=secret_key,
        )

        # Option data clients  
        self.option_historical_client = OptionHistoricalDataClient(
            api_key=api_key,
            secret_key=secret_key,
        )

        # Crypto data clients
        self.crypto_historical_client = CryptoHistoricalDataClient(
            api_key=api_key,
            secret_key=secret_key,
        )

        # Trading client for account/positions
        self.trading_client = TradingClient(
            api_key=api_key,
            secret_key=secret_key,
            paper=is_paper_trading(),
        )

        # News client
        self.news_client = NewsClient(
            api_key=api_key,
            secret_key=secret_key,
        )

    def create_stock_stream(self, raw_data: bool = False):
        """Create a real-time stock data stream (quotes/trades/bars)."""
        feed = DataFeed.SIP if self.is_pro_tier else DataFeed.IEX
        return StockDataStream(
            api_key=self.settings.alpaca.api_key,
            secret_key=self.settings.alpaca.secret_key or "",
            feed=feed,
            raw_data=raw_data
        )

    def create_crypto_stream(self, raw_data: bool = False):
        """Create a real-time crypto data stream (quotes/trades/bars)."""
        return CryptoDataStream(
            api_key=self.settings.alpaca.api_key,
            secret_key=self.settings.alpaca.secret_key or "",
            raw_data=raw_data,
            feed=CryptoFeed.US,
        )

    def create_option_stream(self, raw_data: bool = False, feed: str = 'indicative'):
        """Create a real-time option data stream (quotes/trades/bars)."""
        return OptionDataStream(
            api_key=self.settings.alpaca.api_key,
            secret_key=self.settings.alpaca.secret_key or "",
            raw_data=raw_data,
            feed=OptionsFeed(feed),
        )

    def create_news_stream(self, raw_data: bool = False):
        """Create a real-time news data stream."""
        return NewsDataStream(
            api_key=self.settings.alpaca.api_key,
            secret_key=self.settings.alpaca.secret_key or "",
            raw_data=raw_data
        )
    
    def _check_pro_tier(self) -> bool:
        """Check if account has pro-tier data access"""
        try:
            # Test SIP feed access with a simple stock quote
            request = StockLatestQuoteRequest(
                symbol_or_symbols="SPY",
                feed="sip"
            )
            self.stock_historical_client.get_stock_latest_quote(request)
            return True
        except APIError as e:
            if "subscription" in str(e).lower() or "upgrade" in str(e).lower():
                return False
            # Re-raise if it's a different error
            raise
        except Exception as exc:
            raise RuntimeError("Failed to determine Alpaca data feed tier") from exc
    
    def _get_account_info(self) -> Dict[str, Any]:
        """Get basic account information"""
        try:
            account = self.trading_client.get_account()
            return {
                'account_number': account.account_number,
                'status': account.status,
                'equity': float(account.equity) if account.equity else 0,
                'buying_power': float(account.buying_power) if account.buying_power else 0,
                'cash': float(account.cash) if account.cash else 0,
                'portfolio_value': float(account.portfolio_value) if account.portfolio_value else 0
            }
        except Exception as exc:
            raise RuntimeError("Failed to retrieve Alpaca account info") from exc
    
    def get_stock_bars(self, symbol: str, timeframe: str = '1Day',
                      start: Optional[datetime] = None,
                      end: Optional[datetime] = None,
                      limit: int = 1000) -> pd.DataFrame:
        """Get historical stock bars using StockHistoricalDataClient"""
        if start is None:
            start = now_et() - timedelta(days=365)
        if end is None:
            end = now_et()
        start = pd.Timestamp(start)
        end = pd.Timestamp(end)
        if start.tzinfo is None:
            start = start.tz_localize('UTC')
        if end.tzinfo is None:
            end = end.tz_localize('UTC')
        
        tf = self._parse_timeframe(timeframe)
        profile = self.settings.session_runtime.data_profile
        feed = "sip"
        if profile == 'FREE_DELAYED':
            cutoff = now_et() - timedelta(seconds=900 + self.settings.session_runtime.entitlement_boundary_buffer)
            end = min(end, cutoff)
        if start >= end:
            return pd.DataFrame()

        request = StockBarsRequest(
            symbol_or_symbols=symbol,
            timeframe=tf,
            start=start,
            end=end,
            limit=limit,
            feed=feed
        )

        bars = self.stock_historical_client.get_stock_bars(request)
        result = self._process_stock_bars(bars, symbol)
        result.attrs.update(data_profile=str(profile), feed='sip', request_cutoff=end.isoformat())
        return result
    
    def get_stock_latest_quote(self, symbol: str) -> Dict[str, Any]:
        """Get latest quote for a stock"""
        feed = "sip" if self.is_pro_tier else "iex"

        request = StockLatestQuoteRequest(
            symbol_or_symbols=symbol,
            feed=feed
        )

        quotes = self.stock_historical_client.get_stock_latest_quote(request)
        quote = quotes.get(symbol)

        if not quote:
            raise ValueError(f"No quote data available for {symbol}")
        return {
            'symbol': symbol,
            'bid_price': float(quote.bid_price) if quote.bid_price else 0,
            'bid_size': int(quote.bid_size) if quote.bid_size else 0,
            'ask_price': float(quote.ask_price) if quote.ask_price else 0,
            'ask_size': int(quote.ask_size) if quote.ask_size else 0,
            'timestamp': quote.timestamp,
            'feed_type': feed
        }
    
    def get_option_bars(self, symbol: str, timeframe: str = '1Day',
                       start: Optional[datetime] = None,
                       end: Optional[datetime] = None,
                       limit: int = 1000) -> pd.DataFrame:
        """Get historical option bars using OptionHistoricalDataClient"""
        if start is None:
            start = now_et() - timedelta(days=30)

        tf = self._parse_timeframe(timeframe)

        # OptionBarsRequest has no feed field; the account's entitlement applies.
        request = OptionBarsRequest(
            symbol_or_symbols=symbol,
            timeframe=tf,
            start=start,
            end=end,
            limit=limit
        )

        bars = self.option_historical_client.get_option_bars(request)
        return self._process_option_bars(bars, symbol)
    
    def get_option_latest_quote(self, symbol: str, feed: str | None = None) -> Dict[str, Any]:
        """Get latest quote for an option"""
        feed = self.options_feed if feed is None else feed

        request = OptionLatestQuoteRequest(
            symbol_or_symbols=symbol,
            feed=feed
        )

        quotes = self.option_historical_client.get_option_latest_quote(request)
        quote = quotes.get(symbol)

        if not quote:
            raise ValueError(f"No quote data available for {symbol}")
        return {
            'symbol': symbol,
            'bid_price': float(quote.bid_price) if quote.bid_price else 0,
            'bid_size': int(quote.bid_size) if quote.bid_size else 0,
            'ask_price': float(quote.ask_price) if quote.ask_price else 0,
            'ask_size': int(quote.ask_size) if quote.ask_size else 0,
            'timestamp': quote.timestamp,
            'feed_type': feed
        }
    
    @property
    def options_feed(self) -> str:
        profile = self.settings.session_runtime.data_profile
        return "opra" if profile == "SUBSCRIBED_REALTIME" else "indicative"

    def get_options_chain(
        self, underlying_symbol: str, *, expiration_gte: date | None = None,
        expiration_lte: date | None = None, strike_gte: float | None = None,
        strike_lte: float | None = None, option_type: str | None = None,
        root_symbol: str | None = None,
    ) -> pd.DataFrame:
        """Return option snapshots within the supplied strike and expiry bounds."""
        request = OptionChainRequest(
            underlying_symbol=underlying_symbol, feed=self.options_feed, type=option_type,
            root_symbol=root_symbol,
            expiration_date_gte=expiration_gte, expiration_date_lte=expiration_lte,
            strike_price_gte=strike_gte, strike_price_lte=strike_lte,
        )
        snapshots = self.option_historical_client.get_option_chain(request)
        frame = self._process_options_chain(snapshots)
        if root_symbol is not None and not frame.empty:
            frame = frame.loc[frame.underlying_symbol == root_symbol].copy()
        frame.attrs["feed"] = self.options_feed
        return frame

    def option_penny_program(self, symbol: str) -> bool:
        """Read the price increment flag omitted by the pinned SDK's OptionContract model."""
        contract = self.trading_client.get(f"/options/contracts/{symbol}")
        flag = contract["ppind"]
        if not isinstance(flag, bool):
            raise ValueError(f"Invalid Penny Program indicator for {symbol}.")
        return flag

    def get_crypto_bars(self, symbol: str, timeframe: str = '1Day',
                       start: Optional[datetime] = None,
                       end: Optional[datetime] = None,
                       limit: int = 1000) -> pd.DataFrame:
        """Get historical crypto bars using CryptoHistoricalDataClient"""
        if start is None:
            start = now_et() - timedelta(days=365)
        if end is None:
            end = now_et()
        
        tf = self._parse_timeframe(timeframe)

        request = CryptoBarsRequest(
            symbol_or_symbols=symbol,
            timeframe=tf,
            start=start,
            end=end,
            limit=limit
        )

        bars = self.crypto_historical_client.get_crypto_bars(request)
        return self._process_crypto_bars(bars, symbol)
    
    def get_crypto_latest_quote(self, symbol: str) -> Dict[str, Any]:
        """Get latest quote for a crypto pair"""
        request = CryptoLatestQuoteRequest(symbol_or_symbols=symbol)
        quotes = self.crypto_historical_client.get_crypto_latest_quote(request)
        quote = quotes.get(symbol)

        if not quote:
            raise ValueError(f"No quote data available for {symbol}")
        return {
            'symbol': symbol,
            'bid_price': float(quote.bid_price) if quote.bid_price else 0,
            'bid_size': float(quote.bid_size) if quote.bid_size else 0,
            'ask_price': float(quote.ask_price) if quote.ask_price else 0,
            'ask_size': float(quote.ask_size) if quote.ask_size else 0,
            'timestamp': quote.timestamp
        }
    
    def get_account(self) -> Dict[str, Any]:
        """Get account information"""
        return self.account_info.copy()
    
    def get_positions(self) -> List[Dict[str, Any]]:
        """Get account positions"""
        positions = self.trading_client.get_all_positions()
        return [{
            'symbol': pos.symbol,
            'qty': float(pos.qty),
            'side': pos.side.value if hasattr(pos.side, 'value') else str(pos.side),
            'market_value': float(pos.market_value) if pos.market_value else 0,
            'cost_basis': float(pos.cost_basis) if pos.cost_basis else 0,
            'unrealized_pl': float(pos.unrealized_pl) if pos.unrealized_pl else 0,
            'unrealized_plpc': float(pos.unrealized_plpc) if pos.unrealized_plpc else 0
        } for pos in positions]

    def get_portfolio_history(self, period: str = '1M') -> Dict[str, Any]:
        """Get portfolio history from trading client"""
        request = GetPortfolioHistoryRequest(period=period)
        portfolio_history = self.trading_client.get_portfolio_history(request)

        return {
            'equity': getattr(portfolio_history, 'equity', []),
            'timestamp': getattr(portfolio_history, 'timestamp', []),
            'profit_loss': getattr(portfolio_history, 'profit_loss', []),
            'profit_loss_pct': getattr(
                portfolio_history, 'profit_loss_pct', []
            ),
            'base_value': getattr(portfolio_history, 'base_value', 100000),
            'timeframe': getattr(portfolio_history, 'timeframe', "1D")
        }
    
    def is_option_symbol(self, symbol: str) -> bool:
        """Check if symbol is an options contract"""
        return (
            len(symbol) > 10 and 
            ('C' in symbol[-9:] or 'P' in symbol[-9:]) and 
            any(char.isdigit() for char in symbol[-8:])
        ) or 'C00' in symbol or 'P00' in symbol
    
    def is_crypto_symbol(self, symbol: str) -> bool:
        """Check if symbol is a crypto pair"""
        return '/' in symbol or symbol.endswith('USD') and len(symbol) > 3
    
    def get_bars(self, symbol: str, timeframe: str = '1Day',
                start: Optional[datetime] = None,
                end: Optional[datetime] = None,
                limit: int = 1000) -> pd.DataFrame:
        """Universal method to get bars for any asset type"""
        if self.is_option_symbol(symbol):
            return self.get_option_bars(symbol, timeframe, start, end, limit)
        elif self.is_crypto_symbol(symbol):
            return self.get_crypto_bars(symbol, timeframe, start, end, limit)
        else:
            return self.get_stock_bars(symbol, timeframe, start, end, limit)
    
    def get_latest_quote(self, symbol: str) -> Dict[str, Any]:
        """Universal method to get latest quote for any asset type"""
        if self.is_option_symbol(symbol):
            return self.get_option_latest_quote(symbol)
        elif self.is_crypto_symbol(symbol):
            return self.get_crypto_latest_quote(symbol)
        else:
            return self.get_stock_latest_quote(symbol)
    
    def _parse_timeframe(self, timeframe: str) -> TimeFrame:
        """Convert timeframe string to alpaca-py TimeFrame enum"""
        timeframe_map = {
            '1Min': TimeFrame.Minute,
            '5Min': TimeFrame(5, TimeFrameUnit.Minute),
            '15Min': TimeFrame(15, TimeFrameUnit.Minute),
            '30Min': TimeFrame(30, TimeFrameUnit.Minute),
            '1Hour': TimeFrame.Hour,
            '1Day': TimeFrame.Day,
            '1Week': TimeFrame.Week,
            '1Month': TimeFrame.Month
        }
        return timeframe_map.get(timeframe, TimeFrame.Day)
    
    def _process_bars(self, bars_response, symbol: str, asset_type: str = 'stock') -> pd.DataFrame:
        """
        Unified bar processing logic for all asset types (stock, option, crypto)
        
        Args:
            bars_response: API response containing bar data
            symbol: The asset symbol
            asset_type: Type of asset ('stock', 'option', 'crypto') for volume type handling
        
        Returns:
            DataFrame with processed bar data
        """
        if not bars_response or not hasattr(bars_response, 'data') or symbol not in bars_response.data:
            return pd.DataFrame()
        
        bars = bars_response.data[symbol]
        data = []
        
        for bar in bars:
            # Handle volume type based on asset type (crypto uses float, others use int)
            volume_value = float(bar.volume) if asset_type == 'crypto' else int(bar.volume)
            
            data.append({
                'timestamp': bar.timestamp,
                'open': float(bar.open),
                'high': float(bar.high),
                'low': float(bar.low),
                'close': float(bar.close),
                'volume': volume_value,
                'trade_count': int(bar.trade_count) if bar.trade_count else 0,
                'vwap': float(bar.vwap) if bar.vwap else 0
            })
        
        df = pd.DataFrame(data)
        if not df.empty:
            df.set_index('timestamp', inplace=True)
            df.index = pd.to_datetime(df.index)
            df = df.dropna()
        
        return df
    
    def _process_stock_bars(self, bars_response, symbol: str) -> pd.DataFrame:
        """Process stock bars response into DataFrame"""
        return self._process_bars(bars_response, symbol, 'stock')
    
    def _process_option_bars(self, bars_response, symbol: str) -> pd.DataFrame:
        """Process option bars response into DataFrame"""
        return self._process_bars(bars_response, symbol, 'option')
    
    def _process_crypto_bars(self, bars_response, symbol: str) -> pd.DataFrame:
        """Process crypto bars response into DataFrame"""
        return self._process_bars(bars_response, symbol, 'crypto')

    @staticmethod
    def _parse_option_symbol(symbol: str) -> Optional[Dict[str, Any]]:
        """Parse OCC option symbol into underlying, expiry, type, and strike."""
        match = re.fullmatch(r"([A-Z]{1,6})(\d{6})([CP])(\d{8})", symbol.strip().upper())
        if not match:
            return None

        underlying, date_str, option_type, strike_str = match.groups()
        try:
            expiration = datetime.strptime(date_str, "%y%m%d").date()
        except ValueError:
            return None

        return {
            "underlying_symbol": underlying,
            "expiration_date": expiration,
            "option_type": option_type,
            "strike_price": int(strike_str) / 1000,
        }
    
    def _process_options_chain(self, chain_response) -> pd.DataFrame:
        """Process options chain response into DataFrame"""
        data = []

        for symbol, snapshot in chain_response.items():
            parsed = self._parse_option_symbol(symbol)
            if parsed is None:
                continue

            latest_quote = snapshot.latest_quote
            latest_trade = getattr(snapshot, "latest_trade", None)
            greeks = snapshot.greeks

            data.append({
                'symbol': symbol,
                'underlying_symbol': parsed['underlying_symbol'],
                'option_type': parsed['option_type'],
                'strike_price': parsed['strike_price'],
                'expiration_date': parsed['expiration_date'],
                'bid_price': getattr(latest_quote, 'bid_price', None),
                'ask_price': getattr(latest_quote, 'ask_price', None),
                'bid_size': getattr(latest_quote, 'bid_size', None),
                'ask_size': getattr(latest_quote, 'ask_size', None),
                'quote_timestamp': getattr(latest_quote, 'timestamp', None),
                'last_price': getattr(latest_trade, 'price', None),
                'volume': None,
                'open_interest': None,
                'delta': getattr(greeks, 'delta', None),
                'gamma': getattr(greeks, 'gamma', None),
                'theta': getattr(greeks, 'theta', None),
                'vega': getattr(greeks, 'vega', None),
                'rho': getattr(greeks, 'rho', None),
                'implied_volatility': getattr(snapshot, 'implied_volatility', None),
            })

        frame = pd.DataFrame(data)
        if not frame.empty:
            numeric = ["bid_price", "ask_price", "bid_size", "ask_size", "last_price",
                       "delta", "gamma", "theta", "vega", "rho", "implied_volatility"]
            frame[numeric] = frame[numeric].apply(pd.to_numeric)
        return frame
    
    def get_data_feed_info(self) -> Dict[str, Any]:
        """Get account tier and data-feed information for the UI."""
        account_data = self.get_account()
        return {
            'vip': self.is_pro_tier,
            'using_iex': not self.is_pro_tier,  # Free tier uses IEX
            'account_equity': account_data.get('equity', 0),
            'account_status': account_data.get('status', 'unknown'),
            'pattern_day_trader': False,  # Would need to be fetched from trading client
            'default_feed': 'sip' if self.is_pro_tier else 'iex',
            'has_real_time_data': True,
            'data_delay': 'Real-time',
            'feed_description': 'Securities Information Processor (SIP)' if self.is_pro_tier else 'IEX Real-time + SIP Historical'
        }
