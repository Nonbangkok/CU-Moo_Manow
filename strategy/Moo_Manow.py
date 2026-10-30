from strategy.Strategies_template import Strategy_template


class Moo_Manow(Strategy_template):
    """Small smoke-test strategy for TradeSim 0.2.7, not a tuned entry.

    Buy one 100-share lot per symbol/day during 10:05-11:30. Exit when
    the last price moves +/-1% from the fill price, or from 15:45 onward.
    Market IOC orders let the engine apply the correct daily tick sizes.
    A failed IOC is retried at most once per minute, using actual holdings.
    """

    WATCHLIST = ("ADVANC", "AOT", "BBL", "CPALL", "PTT")
    LOT_SIZE = 100
    TAKE_PROFIT = 0.01
    STOP_LOSS = 0.01

    def __init__(self, handler):
        # Use the portfolio owner supplied by the organizer's runner.
        super().__init__(handler.get_owner(), "Moo_Manow", handler, timeframe="1min")
        self.last_minute = {}
        self.bought_on = {}

    def on_data(self, bar):
        symbol = bar["ShareCode"]
        if symbol not in self.WATCHLIST:
            return

        timestamp = str(bar["Timestamp"])
        day = timestamp[:10]
        minute = timestamp[:16]
        clock = timestamp[11:16]
        # Stay away from opening/closing auctions and the midday break.
        if not ("10:05" <= clock < "12:30" or "14:35" <= clock < "16:25"):
            return
        if self.last_minute.get(symbol) == minute:
            return
        self.last_minute[symbol] = minute

        price = bar["Close"]
        if not price > 0:
            return

        lots = self.handler.get_stock_by_symbol(symbol)
        volume = sum(lot.get_actual_vol() for lot in lots)
        if volume >= self.LOT_SIZE:
            # Also recognize positions carried over from a previous day.
            self.bought_on[symbol] = day
            buy_price = sum(lot.get_buy_price() * lot.get_actual_vol() for lot in lots) / volume
            if (price >= buy_price * (1 + self.TAKE_PROFIT)
                    or price <= buy_price * (1 - self.STOP_LOSS)
                    or clock >= "15:45"):
                self.handler.create_order_at_market(self.LOT_SIZE, "Sell", symbol)
            return

        if self.bought_on.get(symbol) == day or clock >= "11:30":
            return
        # Leave room for slippage and fees; the engine validates exact cost.
        if self.handler.get_cash_balance() < price * self.LOT_SIZE * 1.05:
            return

        self.handler.create_order_at_market(self.LOT_SIZE, "Buy", symbol)
        # An accepted IOC can still fill zero shares. Do not infer a fill
        # from the order response, or a failed attempt would block the day.
        if self.handler.check_port_has_stock(symbol, self.LOT_SIZE):
            self.bought_on[symbol] = day
