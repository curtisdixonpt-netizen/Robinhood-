#!/usr/bin/env python3
"""
Risk-managed Robinhood day-trading example using robin_stocks.

Educational template only. Automated day trading is risky and can lose money.
Review Robinhood's current API/order support, pattern day-trading rules, tax
implications, and your broker's terms before placing live orders.

Environment variables required:
  ROBINHOOD_USERNAME       Robinhood username/email
  ROBINHOOD_PASSWORD       Robinhood password
Optional:
  ROBINHOOD_MFA_CODE       Current MFA code, if your login flow requires one
  TRADING_SYMBOLS          Comma-separated tickers, e.g. "AAPL,MSFT"
  DRY_RUN                  "true" (default) logs intended orders without trading
  POLL_SECONDS             Seconds between strategy checks (default: 60)
"""

from __future__ import annotations

import datetime as dt
import os
import signal
import sys
import time
from dataclasses import dataclass, field
from decimal import Decimal, ROUND_DOWN
from typing import Dict, Iterable, Optional

import robin_stocks.robinhood as rh


ONE = Decimal("1")
POSITION_RISK_FRACTION = Decimal("0.01")  # Use only 1% of account value per trade.
STOP_LOSS_FRACTION = Decimal("0.01")      # Exit 1% below fill price.
TAKE_PROFIT_FRACTION = Decimal("0.02")    # Exit 2% above fill price.
DAILY_DRAWDOWN_LIMIT = Decimal("0.02")    # Shut down after 2% daily account drop.
RSI_PERIOD = 14
RSI_BUY_THRESHOLD = Decimal("30")
RSI_SELL_THRESHOLD = Decimal("70")


def log(message: str) -> None:
    """Print timestamped logs so every action is easy to audit."""
    timestamp = dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")
    print(f"[{timestamp}] {message}", flush=True)


def money(value: Decimal) -> str:
    """Format Decimal values as broker-friendly two-decimal currency strings."""
    return str(value.quantize(Decimal("0.01"), rounding=ROUND_DOWN))


@dataclass
class ManagedPosition:
    """Local record of a position opened by this bot and its protective orders."""

    symbol: str
    quantity: int
    entry_price: Decimal
    buy_order_id: Optional[str] = None
    stop_order_id: Optional[str] = None
    take_profit_order_id: Optional[str] = None
    opened_at: dt.datetime = field(default_factory=lambda: dt.datetime.now(dt.timezone.utc))


class RiskManagedDayTrader:
    """A conservative trading bot with capital-preservation guardrails."""

    def __init__(self, symbols: Iterable[str], dry_run: bool = True, poll_seconds: int = 60) -> None:
        self.symbols = [symbol.strip().upper() for symbol in symbols if symbol.strip()]
        self.dry_run = dry_run
        self.poll_seconds = poll_seconds
        self.positions: Dict[str, ManagedPosition] = {}
        self.start_of_day_equity: Optional[Decimal] = None
        self.running = True

    def login(self) -> None:
        """Authenticate with credentials from environment variables only."""
        username = os.environ.get("ROBINHOOD_USERNAME")
        password = os.environ.get("ROBINHOOD_PASSWORD")
        mfa_code = os.environ.get("ROBINHOOD_MFA_CODE")
        if not username or not password:
            raise RuntimeError("Set ROBINHOOD_USERNAME and ROBINHOOD_PASSWORD environment variables.")

        log("Logging in to Robinhood with credentials from environment variables.")
        rh.login(username=username, password=password, mfa_code=mfa_code, store_session=False)

    def account_equity(self) -> Decimal:
        """Return current account equity used for position sizing and drawdown checks."""
        profile = rh.profiles.load_portfolio_profile()
        equity = profile.get("equity") or profile.get("adjusted_equity_previous_close")
        if equity is None:
            raise RuntimeError("Could not read account equity from Robinhood portfolio profile.")
        return Decimal(str(equity))

    def current_price(self, symbol: str) -> Decimal:
        """Fetch the latest trade price for a symbol."""
        price = rh.stocks.get_latest_price(symbol, includeExtendedHours=False)[0]
        if price is None:
            raise RuntimeError(f"No latest price available for {symbol}.")
        return Decimal(str(price))

    def calculate_rsi(self, symbol: str) -> Optional[Decimal]:
        """Calculate 14-period RSI from 5-minute historical close prices."""
        candles = rh.stocks.get_stock_historicals(symbol, interval="5minute", span="day", bounds="regular") or []
        closes = [Decimal(str(c["close_price"])) for c in candles if c.get("close_price")]
        if len(closes) <= RSI_PERIOD:
            log(f"Skipping {symbol}: need at least {RSI_PERIOD + 1} closes to calculate RSI.")
            return None

        deltas = [closes[i] - closes[i - 1] for i in range(1, len(closes))][-RSI_PERIOD:]
        gains = [max(delta, Decimal("0")) for delta in deltas]
        losses = [abs(min(delta, Decimal("0"))) for delta in deltas]
        avg_gain = sum(gains, Decimal("0")) / Decimal(RSI_PERIOD)
        avg_loss = sum(losses, Decimal("0")) / Decimal(RSI_PERIOD)
        if avg_loss == 0:
            return Decimal("100")
        relative_strength = avg_gain / avg_loss
        return Decimal("100") - (Decimal("100") / (ONE + relative_strength))

    def position_size(self, symbol: str, price: Decimal) -> int:
        """Buy only whole shares whose notional value is at most 1% of equity."""
        max_trade_value = self.account_equity() * POSITION_RISK_FRACTION
        quantity = int((max_trade_value / price).to_integral_value(rounding=ROUND_DOWN))
        log(f"Position size for {symbol}: equity cap ${money(max_trade_value)}, price ${money(price)}, shares {quantity}.")
        return max(quantity, 0)

    def place_protective_orders(self, position: ManagedPosition) -> None:
        """Immediately stage a 1% stop-loss and 2% take-profit after a buy fill.

        These orders are the core risk controls: the stop-loss limits loss on this
        position, while the take-profit exits at a predefined gain. The script also
        monitors them so if one exit fills, the other can be cancelled.
        """
        stop_price = position.entry_price * (ONE - STOP_LOSS_FRACTION)
        take_profit_price = position.entry_price * (ONE + TAKE_PROFIT_FRACTION)
        log(f"Placing stop-loss for {position.symbol}: sell {position.quantity} at ${money(stop_price)} (1% below entry).")
        log(f"Placing take-profit for {position.symbol}: sell {position.quantity} at ${money(take_profit_price)} (2% above entry).")

        if self.dry_run:
            position.stop_order_id = "DRY_RUN_STOP"
            position.take_profit_order_id = "DRY_RUN_LIMIT"
            return

        stop = rh.orders.order_sell_stop_loss(position.symbol, position.quantity, money(stop_price), timeInForce="gfd")
        limit = rh.orders.order_sell_limit(position.symbol, position.quantity, money(take_profit_price), timeInForce="gfd")
        position.stop_order_id = stop.get("id") if isinstance(stop, dict) else None
        position.take_profit_order_id = limit.get("id") if isinstance(limit, dict) else None

    def buy(self, symbol: str) -> None:
        """Open a position and immediately attach protective exit orders."""
        if symbol in self.positions:
            log(f"Already managing an open {symbol} position; not adding risk.")
            return
        price = self.current_price(symbol)
        quantity = self.position_size(symbol, price)
        if quantity < 1:
            log(f"Skipping {symbol}: 1% equity allocation is too small to buy one share.")
            return

        log(f"Buying {quantity} share(s) of {symbol} near ${money(price)}.")
        buy_order_id = "DRY_RUN_BUY"
        execution_price = price
        if not self.dry_run:
            order = rh.orders.order_buy_market(symbol, quantity, timeInForce="gfd")
            buy_order_id = order.get("id") if isinstance(order, dict) else None
            # In production, poll the order until filled and use its average fill price.
            execution_price = self.current_price(symbol)

        position = ManagedPosition(symbol=symbol, quantity=quantity, entry_price=execution_price, buy_order_id=buy_order_id)
        self.positions[symbol] = position
        log(f"Bought {symbol} at execution estimate ${money(execution_price)}; attaching risk controls.")
        self.place_protective_orders(position)

    def cancel_active_orders(self) -> None:
        """Cancel all stock orders before liquidation or shutdown."""
        log("Cancelling all active stock orders.")
        if not self.dry_run:
            rh.orders.cancel_all_stock_orders()

    def liquidate_all_positions(self) -> None:
        """Sell all open stock positions to reduce exposure during circuit breaker."""
        log("Liquidating all open stock positions for risk protection.")
        holdings = rh.account.build_holdings()
        for symbol, holding in holdings.items():
            quantity = int(Decimal(str(holding.get("quantity", "0"))).to_integral_value(rounding=ROUND_DOWN))
            if quantity <= 0:
                continue
            log(f"Liquidating {quantity} share(s) of {symbol} at market.")
            if not self.dry_run:
                rh.orders.order_sell_market(symbol, quantity, timeInForce="gfd")
        self.positions.clear()

    def enforce_daily_circuit_breaker(self) -> None:
        """Stop trading if account equity falls 2% or more from the day's baseline."""
        current_equity = self.account_equity()
        if self.start_of_day_equity is None:
            self.start_of_day_equity = current_equity
            log(f"Start-of-day equity baseline set to ${money(current_equity)}.")
            return

        drawdown = (self.start_of_day_equity - current_equity) / self.start_of_day_equity
        log(f"Daily P&L check: equity ${money(current_equity)}, drawdown {drawdown:.2%}.")
        if drawdown >= DAILY_DRAWDOWN_LIMIT:
            log("Daily circuit breaker triggered: equity dropped 2% or more. Shutting down for the day.")
            self.cancel_active_orders()
            self.liquidate_all_positions()
            self.running = False

    def monitor_exit_orders(self) -> None:
        """Log protective-order status and remove positions once an exit is detected."""
        if self.dry_run:
            return
        open_order_ids = {order.get("id") for order in rh.orders.get_all_open_stock_orders() or []}
        for symbol, position in list(self.positions.items()):
            stop_open = position.stop_order_id in open_order_ids
            limit_open = position.take_profit_order_id in open_order_ids
            if not stop_open and position.stop_order_id:
                log(f"Stop-loss triggered or closed for {symbol}; cancelling paired take-profit if still open.")
                if limit_open and position.take_profit_order_id:
                    rh.orders.cancel_stock_order(position.take_profit_order_id)
                self.positions.pop(symbol, None)
            elif not limit_open and position.take_profit_order_id:
                log(f"Take-profit triggered or closed for {symbol}; cancelling paired stop-loss if still open.")
                if stop_open and position.stop_order_id:
                    rh.orders.cancel_stock_order(position.stop_order_id)
                self.positions.pop(symbol, None)

    def evaluate_strategy(self, symbol: str) -> None:
        """Example strategy: buy RSI<30, sell/avoid RSI>70 using 5-minute candles."""
        rsi = self.calculate_rsi(symbol)
        if rsi is None:
            return
        log(f"{symbol} 5-minute RSI is {rsi:.2f}.")
        if rsi < RSI_BUY_THRESHOLD:
            self.buy(symbol)
        elif rsi > RSI_SELL_THRESHOLD and symbol in self.positions:
            log(f"{symbol} RSI above 70; cancelling protective orders and exiting position at market.")
            self.cancel_active_orders()
            position = self.positions.pop(symbol)
            if not self.dry_run:
                rh.orders.order_sell_market(symbol, position.quantity, timeInForce="gfd")

    def run(self) -> None:
        """Main loop: check risk first, then exits, then new entries."""
        self.login()
        log(f"Starting trader for {', '.join(self.symbols)}. DRY_RUN={self.dry_run}.")
        while self.running:
            self.enforce_daily_circuit_breaker()
            if not self.running:
                break
            self.monitor_exit_orders()
            for symbol in self.symbols:
                self.evaluate_strategy(symbol)
            time.sleep(self.poll_seconds)
        log("Trader stopped.")


def parse_bool(value: str) -> bool:
    return value.strip().lower() in {"1", "true", "yes", "y", "on"}


def main() -> int:
    symbols = os.environ.get("TRADING_SYMBOLS", "AAPL").split(",")
    dry_run = parse_bool(os.environ.get("DRY_RUN", "true"))
    poll_seconds = int(os.environ.get("POLL_SECONDS", "60"))
    trader = RiskManagedDayTrader(symbols=symbols, dry_run=dry_run, poll_seconds=poll_seconds)

    def stop(_signum: int, _frame: object) -> None:
        log("Shutdown signal received; cancelling active orders before exit.")
        trader.cancel_active_orders()
        trader.running = False

    signal.signal(signal.SIGINT, stop)
    signal.signal(signal.SIGTERM, stop)
    trader.run()
    return 0


if __name__ == "__main__":
    sys.exit(main())
