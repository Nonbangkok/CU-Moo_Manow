import numpy as np

from strategy.Strategies_template import Strategy_template


class Moo_Manow(Strategy_template):
    """Trend + low-volatility SET50 basket, held overnight.

    Once a day (from closes up to yesterday) every stock is scored:
        0.5 * pct-rank(close / SMA100 - 1) + 1.0 * pct-rank(-stdev of 60 daily returns)
    The portfolio holds the TOP_K best scores. A held stock stays until its
    rank falls below EXIT_RANK (hysteresis keeps turnover and fees low).
    About TARGET_EXPOSURE of NAV is invested, split equally.

    Intraday the stock is only bought/sold toward that target, in market IOC
    orders sized by what the tape can fill. Once a position is built and up
    TAKE_PROFIT, its oldest lots (about TAKE_PROFIT_FRACTION of it) are sold
    whole and bought back: the engine only counts a Round-Trip when a FIFO
    lot is fully closed, so selling an arbitrary share count locks in the
    gain but not the win. A position down STOP_LOSS is closed.

    The engine builds one instance per symbol, so the daily ranking is
    computed once and shared through the class-level _plans cache.
    """

    UNIVERSE = (
        "ADVANC", "AOT", "AWC", "BANPU", "BBL", "BCP", "BDMS", "BEM", "BH", "BJC",
        "CCET", "COM7", "CPALL", "CPF", "CPN", "CRC", "DELTA", "EGCO", "GPSC", "GULF",
        "HMPRO", "IVL", "KBANK", "KKP", "KTC", "LH", "MINT", "MRDIYT", "MTC", "OR",
        "OSP", "PTT", "PTTEP", "PTTGC", "RATCH", "SCB", "SCC", "SCGP", "TCAP", "TFG",
        "THAI", "TIDLOR", "TISCO", "TOP", "TRUE", "TTB", "TU", "WHA",
    )
    SMA_DAYS = 100
    VOL_DAYS = 60
    W_TREND = 0.5
    W_LOWVOL = 1.0
    TOP_K = 10
    EXIT_RANK = 18
    EXIT_RANK_LOSING = 30
    TARGET_EXPOSURE = 0.90
    TAKE_PROFIT = 0.03
    TAKE_PROFIT_FRACTION = 1 / 3
    TAKE_PROFIT_MIN_BUILT = 0.8  # no take-profit while still buying the position
    TAKE_PROFIT_MAX_FRACTION = 0.5  # never sell more than this of a position on a take-profit
    # One buy order is one FIFO lot; keeping lots small lets a take-profit
    # close whole lots without dumping most of the position.
    MAX_BUY_FRACTION = 0.25
    STOP_LOSS = 0.10
    TOP_UP_GAP = 0.10
    LOT = 100
    ACT_EVERY_N_TICKS = 20
    # Every fill pays one price step of slippage (measured ~0.36% a side on
    # the Sep 2026 tapes), so skip new buys whose step is a large fraction of
    # the price (mostly cheap stocks).
    MAX_TICK_FRACTION = 0.005
    # SET price steps: (price below, tick). The table changes on 2026-11-16.
    TICKS_OLD = ((2, 0.01), (5, 0.02), (10, 0.05), (25, 0.10), (100, 0.25), (200, 0.50), (400, 1.00), (1e12, 2.00))
    TICKS_NEW = ((2, 0.01), (10, 0.02), (25, 0.05), (50, 0.10), (100, 0.25), (200, 0.50), (400, 1.00), (1e12, 2.00))
    NEW_TICKS_AFTER = "2026-11-13"  # last trading day before the new table

    _plans = {}  # previous trading day -> {"targets": set, "exits": set}

    def __init__(self, handler):
        # The organizer's validator extracts the team name as a literal.
        super().__init__("Moo_Manow", "Moo_Manow", handler, timeframe="1min")
        self.plan = self._daily_plan()
        self.ticks = 0
        self.target_volume = None
        self.day_done = False  # no more buying today (stop-loss hit)
        self.took_profit = False
        self.tp_goal_held = None  # shares to keep after a take-profit still being filled

    def _daily_plan(self):
        history = {s: self.handler.get_historical_data(s, self.SMA_DAYS + 1) for s in self.UNIVERSE}
        last_dates = [h[-1]["Date"] for h in history.values() if h]
        if not last_dates:
            return {"targets": set(), "exits": set()}  # no history (CI dry-run)
        key = str(max(last_dates))
        if key in self._plans:
            return self._plans[key]

        ticks = self.TICKS_NEW if key[:10] >= self.NEW_TICKS_AFTER else self.TICKS_OLD
        trend, lowvol, too_coarse = {}, {}, set()
        last_close = {s: bars[-1]["Close"] for s, bars in history.items() if bars}
        for symbol, bars in history.items():
            if len(bars) < self.SMA_DAYS + 1 or str(bars[-1]["Date"]) != key:
                continue
            closes = np.array([b["Close"] for b in bars], dtype=float)
            if not (closes > 0).all():
                continue
            tick = next(t for below, t in ticks if closes[-1] < below)
            if tick / closes[-1] > self.MAX_TICK_FRACTION:
                too_coarse.add(symbol)
            trend[symbol] = closes[-1] / closes[-self.SMA_DAYS:].mean() - 1
            returns = np.diff(closes[-(self.VOL_DAYS + 1):]) / closes[-(self.VOL_DAYS + 1):-1]
            lowvol[symbol] = -returns.std()

        symbols = list(trend)
        n = len(symbols)
        score = {s: 0.0 for s in symbols}
        for weight, values in ((self.W_TREND, trend), (self.W_LOWVOL, lowvol)):
            for position, s in enumerate(sorted(symbols, key=values.get)):
                score[s] += weight * (position + 1) / n
        ranked = sorted(symbols, key=score.get, reverse=True)
        rank = {s: i + 1 for i, s in enumerate(ranked)}

        targets, held = set(), set()
        for row in self.handler.get_all_stocks_info():
            symbol = row["Symbol"]
            held.add(symbol)
            # Selling at a loss also pays fees twice, so a losing position
            # gets more room before it is swapped out.
            lots = self.handler.get_stock_by_symbol(symbol)
            volume = sum(lot.get_actual_vol() for lot in lots)
            cost = sum(lot.get_buy_price() * lot.get_actual_vol() for lot in lots) / volume if volume else 0
            losing = symbol in last_close and last_close[symbol] < cost
            if rank.get(symbol, n + 1) <= (self.EXIT_RANK_LOSING if losing else self.EXIT_RANK):
                targets.add(symbol)
        for s in ranked:
            if len(targets) >= self.TOP_K:
                break
            if s not in too_coarse:
                targets.add(s)
        plan = {"targets": targets, "exits": held - targets}
        self._plans.clear()  # keep only today's plan
        self._plans[key] = plan
        return plan

    @staticmethod
    def _oldest_whole_lots(lots, want, limit):
        """Shares in the oldest lots whose total first reaches `want` without
        passing `limit` (at least one lot). The engine sells FIFO, so selling
        exactly this many closes those lots in full and each one counts as a
        Round-Trip."""
        total = 0
        for lot in sorted(lots, key=lambda lot: lot.buy_time):
            if total and total + lot.get_actual_vol() > limit:
                break
            total += lot.get_actual_vol()
            if total >= want:
                break
        return total

    def on_data(self, bar):
        symbol = bar["ShareCode"]
        is_target = symbol in self.plan["targets"]
        if not is_target and symbol not in self.plan["exits"]:
            return

        self.ticks += 1
        if self.ticks % self.ACT_EVERY_N_TICKS:
            return
        clock = str(bar["Timestamp"])[11:16]
        # Continuous trading only: skip auctions and the midday break.
        if not ("10:00" <= clock < "12:28" or "14:32" <= clock < "16:25"):
            return
        price = bar["Close"]
        if not price > 0:
            return

        lots = self.handler.get_stock_by_symbol(symbol)
        held = sum(lot.get_actual_vol() for lot in lots)

        if not is_target or self.day_done:
            if held >= self.LOT:
                self.handler.create_order_at_market(held, "Sell", symbol)
            return

        if self.target_volume is None:
            nav = self.handler.get_portfolio_info()["Net Asset Value"]
            budget = nav * self.TARGET_EXPOSURE / self.TOP_K
            self.target_volume = int(budget / price) // self.LOT * self.LOT

        if self.tp_goal_held is not None:
            # A take-profit sell fills only up to the tick's volume; keep
            # selling until the planned lots are gone, then allow buying back.
            if held > self.tp_goal_held:
                self.handler.create_order_at_market(held - self.tp_goal_held, "Sell", symbol)
                return
            self.tp_goal_held = None

        if held >= self.LOT:
            cost = sum(lot.get_buy_price() * lot.get_actual_vol() for lot in lots) / held
            if price <= cost * (1 - self.STOP_LOSS):
                self.day_done = True
                self.handler.create_order_at_market(held, "Sell", symbol)
                return
            if (not self.took_profit and held >= self.target_volume * self.TAKE_PROFIT_MIN_BUILT
                    and price >= cost * (1 + self.TAKE_PROFIT)):
                volume = self._oldest_whole_lots(lots, held * self.TAKE_PROFIT_FRACTION,
                                                 held * self.TAKE_PROFIT_MAX_FRACTION)
                if volume >= self.LOT:
                    self.took_profit = True
                    self.tp_goal_held = held - volume
                    self.handler.create_order_at_market(volume, "Sell", symbol)
                    return

        missing = (self.target_volume - held) // self.LOT * self.LOT
        # Small top-ups cost fees and pile up tiny lots; only fill real gaps.
        if missing < max(self.LOT, self.target_volume * self.TOP_UP_GAP):
            return
        # Leave room for slippage and fees; the engine validates exact cost.
        affordable = int(self.handler.get_cash_balance() / (price * 1.01)) // self.LOT * self.LOT
        max_lot = max(self.LOT, int(self.target_volume * self.MAX_BUY_FRACTION) // self.LOT * self.LOT)
        volume = min(missing, affordable, max_lot)
        if volume >= self.LOT:
            self.handler.create_order_at_market(volume, "Buy", symbol)
