import numpy as np

from strategy.Strategies_template import Strategy_template


class Moo_Manow(Strategy_template):
    """Defensive SET50 basket for a 20-day Excess-Return race, held overnight.

    Stock selection (once a day, from closes up to yesterday, via get_historical_data):
        score = 0.5 * pct-rank(close / SMA100 - 1)        trend
              + 1.0 * pct-rank(-stdev of 60 daily returns) low volatility
              + 1.0 * pct-rank(-beta to SET50, 60 days)    low beta
    The portfolio holds the TOP_K best scores, equal-weighted at TARGET_EXPOSURE of NAV.
    Hysteresis keeps turnover (and the ~1% round-trip cost) low: a held stock stays while its
    rank is <= EXIT_RANK; a held stock that is under water stays while rank <= EXIT_RANK_LOSING,
    because a sale at a loss both pays fees twice and books a losing Round-Trip (the
    competition needs Expected Payoff > 0). Names whose price step is a large fraction of the
    price, names with an XD date inside the window (the simulator pays no dividends) and names
    at risk of leaving SET50 at the December review are never bought.

    Risk budget (competition rule: Portfolio MaxDD < 1.5 x Benchmark MaxDD, both on end-of-day
    values since LEAGUE_START): each morning the budget used so far is measured from the SET50
    closes and the engine's own Max NAV; when most of it is used, the exposure target is cut.
    The exposure target is never allowed below what is needed to finish the 20 days with an
    Average Portfolio Exposure >= 50%. Late in the day an intraday estimate of today's SET50
    close (free-float-weighted proxy of the constituents' last prices) is compared with today's
    NAV, and if the drawdown is about to breach the limit everything is sold before the close
    (only end-of-day NAV counts for the drawdown).

    Execution: market IOC orders, sized to what the tape can fill, inside the continuous sessions.
    An order fills one price step beyond the last traded price whichever side that trade was on,
    and the last price hops between the bid and the ask, so a sell is sent while the last price
    sits on the upper of the two recent levels and a buy while it sits on the lower one (about
    15 bp better per side on the September tapes, research/exec_side.py); after SIDE_PATIENCE_MIN
    minutes without such a tick the order goes anyway. Sells may start at the open (prices fade
    after the opening print); buys start a few minutes later. A position up TAKE_PROFIT has its oldest whole lots sold
    (each closed lot is a winning Round-Trip); a position down STOP_LOSS is closed.

    The engine builds one instance per symbol; the daily plan is computed once and shared
    through class-level state.
    """

    UNIVERSE = (
        "ADVANC", "AOT", "AWC", "BANPU", "BBL", "BCP", "BDMS", "BEM", "BH", "BJC",
        "CCET", "COM7", "CPALL", "CPF", "CPN", "CRC", "DELTA", "EGCO", "GPSC", "GULF",
        "HMPRO", "IVL", "KBANK", "KKP", "KTC", "LH", "MINT", "MRDIYT", "MTC", "OR",
        "OSP", "PTT", "PTTEP", "PTTGC", "RATCH", "SCB", "SCC", "SCGP", "TCAP", "TFG",
        "THAI", "TIDLOR", "TISCO", "TOP", "TRUE", "TTB", "TU", "WHA",
    )
    LEAGUE_START = "2026-11-02"
    LEAGUE_DAYS = 20

    # --- selection ---
    SMA_DAYS = 100
    VOL_DAYS = 60
    BETA_DAYS = 60
    W_TREND = 0.5
    W_LOWVOL = 1.0
    W_LOWBETA = 1.0
    TOP_K = 10
    # Late in the league a swap costs ~0.1% of NAV (two commissions + two ticks) against an
    # unproven edge over the few days left, while the Best Alpha award needs Total Return >= 0.
    # Winners therefore get the same wide band as losers: only a name that falls past rank 30 is
    # replaced (GULF and KBANK sat at ranks 18-27 on most days in Oct-Nov 2026).
    # From 19 Nov 2026 (8 days left) rank exits are off: the EP check before a rank exit uses
    # yesterday's close, not the price actually received, so one exit could turn Expected
    # Payoff negative on the last days. A rank of 99 is above any SET50 rank, so no held name
    # is sold for its rank; the hedge, the MDD budget, the guard and the EP-checked stop are unchanged.
    EXIT_RANK = 99
    EXIT_RANK_LOSING = 99
    MAX_TICK_FRACTION = 0.005   # skip names whose price step costs more than this per side
    # Do not buy: expected SET50 deletions at the Dec-2026 review (LH, OSP, TIDLOR, MRDIYT) and
    # TRUE, which goes XD on 2026-11-13 (0.16 baht the simulator will not pay us).
    NO_BUY = ("LH", "OSP", "TIDLOR", "MRDIYT", "TRUE")
    XD_DATES = {"TRUE": "2026-11-13"}
    XD_SELL_DAYS = 2            # sell a holding this many trading days before its XD date
    # Post-earnings drift (research/earnings_drift.py, 281 SET50 reactions 2024-26): a reaction
    # worse than -7% vs SET50 on >=1.5x volume inside a reporting window keeps falling 4-6% over
    # the next 10-15 days and bounces in fewer than 1 case in 4 (placebo jumps of that size bounce
    # instead); milder reactions (-4..-7%) drift too little to pay the ~1% cost of replacing the
    # position. Such a holding is sold the next morning, subject to the Expected-Payoff rule below.
    # Reporting windows: general names 02-15..03-05, 05-01..05-17, 08-01..08-17, 11-01..11-17;
    # banks 01-15..01-25, 04-15..04-25, 07-15..07-25, 10-15..10-25.
    REACTION_DROP = 0.07
    REACTION_VOLUME = 1.5
    REPORT_WINDOWS = (("01-15", "01-25"), ("02-15", "03-05"), ("04-15", "04-25"), ("05-01", "05-17"),
                      ("07-15", "07-25"), ("08-01", "08-17"), ("10-15", "10-25"), ("11-01", "11-17"))

    # --- exposure and risk budget ---
    TARGET_EXPOSURE = 0.82      # the scored basket; the hedge sleeve below comes on top
    # Benchmark hedge: the two largest SET50 weights (DELTA 8.9%, PTT 8.8% of the index) held at
    # half their index weight whatever their score. Not a view on either stock: without them the
    # Excess Return is structurally short ~18% of the benchmark, and the replay from the current
    # portfolio shows this sleeve cuts the spread of the final Excess Return by a quarter at an
    # unchanged mean (research/hedge_test.py). Exempt from the ranking, take-profit and crash filter.
    HEDGE = {"DELTA": 0.045, "PTT": 0.044}
    MIN_AVG_EXPOSURE = 0.53     # rule is 50%; keep a margin
    EXPO_WHEN_STRETCHED = 0.70  # drawdown budget more than 75% used
    EXPO_WHEN_CRITICAL = 0.55   # drawdown budget more than 90% used
    GUARD_FROM = "15:45"
    GUARD_FRAC = 0.90           # intraday: sell everything if DD > this fraction of the limit
    GUARD_MIN_DAY_LOSS = 0.30   # ... and today has cost at least this many % of NAV

    # --- execution ---
    TAKE_PROFIT = 0.03
    TAKE_PROFIT_UNTIL_CUSHION = 10_000.0  # THB of realized Round-Trip P&L; above this no more take-profits
    TAKE_PROFIT_FRACTION = 1 / 3
    TAKE_PROFIT_MIN_BUILT = 0.8
    TAKE_PROFIT_MAX_FRACTION = 0.5
    MAX_BUY_FRACTION = 0.25     # one buy order is one FIFO lot; keep lots small
    STOP_LOSS = 0.10
    # A sale at a loss is only allowed while the realized Round-Trip P&L stays positive after it
    # (Expected Payoff > 0 is a qualification rule); otherwise the position is frozen: kept, never
    # topped up, and only sold once a take-profit can close its lots at a gain.
    EP_MARGIN = 500.0           # THB of realized Round-Trip P&L to keep in hand
    CRASH_1D = 0.06             # do not open a new position in a name that fell this much yesterday ...
    CRASH_5D = 0.10             # ... or this much over the last 5 days
    TOP_UP_GAP = 0.10
    LOT = 100
    ACT_EVERY_N_TICKS = 20
    SIDE_PATIENCE_MIN = 15      # wait at most this long for the last price to be on the right side
    NO_WAIT_FROM = "16:10"      # too late in the day to wait for a better tick
    # One-day reversal in SET50 large caps (market-adjusted next-day return about +10 bp after a
    # down day, -9 bp after an up day): a new buy waits a day after a jump, a planned sale of a
    # winner waits a day after a slump. Never deferred for more than the day itself.
    DEFER_MOVE = 0.015
    SELL_FROM = "10:00"
    BUY_FROM = "10:10"
    MORNING_END = "12:28"
    AFTERNOON_START = "14:02"   # the afternoon auction prints at ~13:57-13:59 in the competition tapes
    LAST_ORDER = "16:25"

    # --- endgame bet, 23-27 Nov 2026 (research/REPORT.md sections 21-22) ---
    # The 20 Nov close left Total Return below zero and Best Alpha needs Return >= 0, so the last week only pays on
    # paths that end above zero and above the rivals: the team that trails needs variance, the one ahead needs calm.
    # Stage 1 (Monday): the four lowest-beta holdings are sold, each sale checked against the Expected-Payoff rule
    # at the price on the tape, and the proceeds plus the idle cash go into BET_NAME, the most volatile name of the
    # index. Stage 2 (Thursday): if the bet is still on and the previous close shows Total Return below the
    # stage's threshold, every other sellable holding follows. Lock: once a close shows Total Return >=
    # BET_LOCK_RETURN the bet is sold back to its hedge weight the next morning and nothing is bought again; on the last
    # day (BET_INTRADAY_AFTER) the same sale runs intraday instead, the moment Total Return touches BET_INTRADAY_LOCK.
    # If stage 1 did not run on its day (this code reached main after Monday's cut-off), it runs on Tuesday instead.
    # While the bet is live nothing else is bought, no profit is taken, and the drawdown guard and the morning
    # exposure cut are off: both would only sell what the bet needs to recover. There is no stop on the bet,
    # since selling it at a loss would break Expected Payoff > 0.
    BET_STAGES = (
        # (last close before the stage's trading day, run only if Total Return % is below this (None = always), holdings sold)
        ("2026-11-20", None, ("TISCO", "BBL", "KBANK", "SCB")),
        ("2026-11-25", -0.5, ("TISCO", "BBL", "KBANK", "SCB", "ADVANC", "EGCO", "MINT", "GULF", "CPN")),  # Thursday (moved from Wednesday on 25 Nov)
    )
    BET_RETRY = "2026-11-23"    # stage 1 runs after this close instead if the bet was not built on its own day
    BET_NAME = "DELTA"
    BET_LOCK_RETURN = 99.0      # % Total Return at a close (99 = off: replaced by the intraday lock below)
    # Intraday lock (Friday 27 Nov, research/lock-rule.md): on the trading days after the BET_INTRADAY_AFTER close, the
    # moment the engine's own Total Return (handler.get_roi(): NAV marked to every holding's last traded price, updated
    # by the engine on every tick) touches BET_INTRADAY_LOCK %, the bet is sold back to its hedge weight, once. The sale
    # goes through the same Expected-Payoff check and side-timed orders as the morning lock; nothing is bought after it.
    BET_INTRADAY_LOCK = 0.7
    BET_INTRADAY_AFTER = "2026-11-26"
    # All-in (contingency, Friday only = the BET_INTRADAY_AFTER watch day; () = off): each BET_ALLIN holding is cut from
    # its OLDEST FIFO lot only, down to 100 shares left in that lot, so no lot is ever closed and the Round-Trip count and
    # Expected Payoff do not move (that is the only case in which these sales skip the EP check); the cash goes into
    # BET_NAME up to BET_ALLIN_MAX_WEIGHT of NAV through the stage buy path. The intraday lock still sells BET_NAME back.
    BET_ALLIN = ("BH", "GULF", "PTT")
    BET_ALLIN_MAX_WEIGHT = 0.985
    BET_MAX_WEIGHT = 0.90       # the bet is never built beyond this fraction of NAV
    BET_CASH_RESERVE = 0.003    # fraction of NAV left in cash
    BET_EP_MARGIN = 3000.0      # THB of realized Round-Trip P&L kept in hand through the bet's sales
    START_CASH = 10_000_000.0

    TICKS_OLD = ((2, 0.01), (5, 0.02), (10, 0.05), (25, 0.10), (100, 0.25), (200, 0.50), (400, 1.00), (1e12, 2.00))
    TICKS_NEW = ((2, 0.01), (10, 0.02), (25, 0.05), (50, 0.10), (100, 0.25), (200, 0.50), (400, 1.00), (1e12, 2.00))
    NEW_TICKS_AFTER = "2026-11-13"  # last trading day before the new table (effective 2026-11-16)

    # SET50 weights, free-float adjusted, as of 2026-11-06 (KTB and TLI are not tradable here
    # and are left out). Used only for the intraday estimate of today's index close.
    INDEX_W = {
        "DELTA": 0.0893, "PTT": 0.0878, "KBANK": 0.0717, "SCB": 0.0646, "ADVANC": 0.0590, "BBL": 0.0573,
        "GULF": 0.0495, "BDMS": 0.0446, "CPALL": 0.0433, "AOT": 0.0432, "CPN": 0.0338, "PTTEP": 0.0332,
        "SCC": 0.0316, "TRUE": 0.0191, "CRC": 0.0183, "BH": 0.0190, "TTB": 0.0156, "PTTGC": 0.0158,
        "CPF": 0.0132, "KKP": 0.0125, "TISCO": 0.0141, "MINT": 0.0114, "GPSC": 0.0062, "OR": 0.0064,
        "TOP": 0.0109, "IVL": 0.0073, "MTC": 0.0036, "WHA": 0.0083, "BANPU": 0.0083, "KTC": 0.0067,
        "BEM": 0.0065, "COM7": 0.0062, "BCP": 0.0052, "HMPRO": 0.0055, "THAI": 0.0106, "SCGP": 0.0050,
        "AWC": 0.0043, "RATCH": 0.0061, "EGCO": 0.0048, "TCAP": 0.0095, "CCET": 0.0043, "BJC": 0.0034,
        "OSP": 0.0050, "TU": 0.0054, "LH": 0.0049, "TIDLOR": 0.0044, "TFG": 0.0021, "MRDIYT": 0.0018,
    }

    _plans = {}        # history key -> plan dict (one per trading day)
    _last_px = {}      # symbol -> latest price seen today
    # symbol -> ([clock "HH:MM", ...], [price, ...]) one entry per minute, in clock order. The engine
    # feeds the symbols' ticks round-robin by tick number, not by clock, so at any moment the other
    # symbols' latest prices may be hours ahead of or behind this symbol's clock; the guard therefore
    # only ever reads prices stamped at or before the clock of the tick it is running on.
    _px_hist = {}
    _guard = {"key": None, "sold": False, "checks": 0, "cushion": 0.0}
    # "res": symbol -> loss (THB, <= 0) reserved by a bet sale that is still being worked; "locked": the intraday lock fired today
    # "seen": symbols whose first tick of the day has been marked
    _bet = {"res": {}, "locked": False, "seen": set()}

    def __init__(self, handler):
        # The organizer's validator extracts the team name as a literal.
        super().__init__("Moo_Manow", "Moo_Manow", handler, timeframe="1min")
        self.plan = self._daily_plan()
        self.ticks = 0
        self.target_volume = None
        self.day_done = False
        self.took_profit = False
        self.tp_goal_held = None
        self.prev_px = None     # last price seen for this symbol
        self.level = 0          # +1: the last price change was up (last trade at the ask side), -1: down
        self.wait_side = None   # side of the order being worked; evaluated on every favourable tick
        self.wait_from = None   # clock of the last order sent or of the first deferral
        self._touched = False

    # ------------------------------------------------------------------ daily plan
    def _daily_plan(self):
        n_hist = max(self.SMA_DAYS, self.VOL_DAYS, self.BETA_DAYS) + 1
        history = {s: self.handler.get_historical_data(s, n_hist) for s in self.UNIVERSE}
        index = self.handler.get_historical_data("SET50", 260)
        last_dates = [h[-1]["Date"] for h in history.values() if h]
        if not last_dates:
            return self._empty_plan()  # no history (CI dry-run)
        key = str(max(last_dates))
        if key in self._plans:
            return self._plans[key]

        ticks = self.TICKS_NEW if key[:10] >= self.NEW_TICKS_AFTER else self.TICKS_OLD
        idx_ret = {}
        if len(index) > 1:
            for a, b in zip(index[:-1], index[1:]):
                if a["Close"] > 0:
                    idx_ret[str(b["Date"])] = b["Close"] / a["Close"] - 1

        trend, lowvol, lowbeta, too_coarse, last_close, ret1, ret5, volratio = {}, {}, {}, set(), {}, {}, {}, {}
        for symbol, bars in history.items():
            if not bars:
                continue
            last_close[symbol] = bars[-1]["Close"]
            if len(bars) < n_hist or str(bars[-1]["Date"]) != key:
                continue
            closes = np.array([b["Close"] for b in bars], dtype=float)
            if not (closes > 0).all():
                continue
            tick = next(t for below, t in ticks if closes[-1] < below)
            if tick / closes[-1] > self.MAX_TICK_FRACTION:
                too_coarse.add(symbol)
            ret1[symbol] = closes[-1] / closes[-2] - 1
            ret5[symbol] = closes[-1] / closes[-6] - 1
            vols = [b["Volume"] for b in bars[-21:-1]]
            volratio[symbol] = bars[-1]["Volume"] / (sum(vols) / len(vols)) if vols and sum(vols) > 0 else 0.0
            trend[symbol] = closes[-1] / closes[-self.SMA_DAYS:].mean() - 1
            returns = closes[1:] / closes[:-1] - 1
            lowvol[symbol] = -returns[-self.VOL_DAYS:].std()
            pairs = [(returns[i], idx_ret[str(bars[i + 1]["Date"])])
                     for i in range(len(returns) - self.BETA_DAYS, len(returns)) if str(bars[i + 1]["Date"]) in idx_ret]
            if len(pairs) >= 30:
                x = np.array([p[1] for p in pairs]); y = np.array([p[0] for p in pairs])
                var = x.var()
                lowbeta[symbol] = -(((x - x.mean()) * (y - y.mean())).mean() / var if var > 0 else 1.0)
            else:
                lowbeta[symbol] = -1.0

        symbols = list(trend)
        n = len(symbols)
        score = {s: 0.0 for s in symbols}
        for weight, values in ((self.W_TREND, trend), (self.W_LOWVOL, lowvol), (self.W_LOWBETA, lowbeta)):
            for position, s in enumerate(sorted(symbols, key=values.get)):
                score[s] += weight * (position + 1) / n
        ranked = sorted(symbols, key=score.get, reverse=True)
        rank = {s: i + 1 for i, s in enumerate(ranked)}

        # --- portfolio state (from the engine) ---
        info = self.handler.get_portfolio_info()
        cash = float(info["Cash Balance"])
        held, held_value, losing, loss_thb = set(), 0.0, set(), {}
        for row in self.handler.get_all_stocks_info():
            symbol = row["Symbol"]
            lots = self.handler.get_stock_by_symbol(symbol)
            volume = sum(lot.get_actual_vol() for lot in lots)
            if volume <= 0:
                continue
            held.add(symbol)
            price = last_close.get(symbol, row["Market Price"])
            held_value += volume * price
            cost = sum(lot.get_buy_price() * lot.get_actual_vol() for lot in lots) / volume
            if price < cost:
                losing.add(symbol)
                loss_thb[symbol] = (self._net_sell(price, ticks) - cost) * volume
        nav = cash + held_value
        rt_cushion = float(info["Expected Payoff"] or 0.0) * int(info["Round-Trip Count"] or 0)

        # endgame bet: which stage, if any, runs today, and whether the bet is to be sold back
        ret_prev = (nav / self.START_CASH - 1) * 100
        day = key[:10]
        bet_live = day >= self.BET_STAGES[0][0] and self.BET_NAME in last_close
        bet_value = sum(lot.get_actual_vol() for lot in self.handler.get_stock_by_symbol(self.BET_NAME)) * last_close.get(self.BET_NAME, 0.0)
        bet_on = bet_value > 1.5 * self.HEDGE.get(self.BET_NAME, 0.0) * nav     # built and not yet sold back
        stage = next((st for st in self.BET_STAGES if st[0] == day), None) if bet_live else None
        if bet_live and day == self.BET_RETRY and not bet_on and ret_prev < self.BET_LOCK_RETURN:
            stage = self.BET_STAGES[0]  # no lock can have sold the bet yet, so "not on" means stage 1 never ran
        bet_entry = stage is not None and (stage[1] is None or (bet_on and ret_prev < stage[1]))
        bet_exits = {s for s in stage[2] if s in held} if bet_entry else set()
        bet_lock = bet_live and not bet_entry and bet_on and ret_prev >= self.BET_LOCK_RETURN
        bet_watch = bet_live and not bet_entry and not bet_lock and bet_on and day >= self.BET_INTRADAY_AFTER

        xd_soon_all = {s for s, d in self.XD_DATES.items() if key < d <= self._add_days(key, self.XD_SELL_DAYS + 3)}

        # --- risk budget: benchmark max drawdown since the league started ---
        bench = [b["Close"] for b in index if str(b["Date"]) >= self.LEAGUE_START]
        bench_mdd = self._max_dd(bench)
        max_nav = info["Max NAV"] or nav
        dd_known = max(info["Previous Day Max DD (%)"] or 0.0, (max_nav - nav) / max_nav * 100 if max_nav else 0.0)
        limit = 1.5 * bench_mdd
        # No benchmark drawdown yet means no budget at all: stay light until the index dips.
        used = dd_known / limit if limit > 0 else (1.0 if dd_known > 0 else 0.0)
        days_done = len(bench)
        days_left = max(self.LEAGUE_DAYS - days_done, 1)
        expo_sum = float(info["Average Exposure"] or 0.0) * days_done
        need_avg = (self.MIN_AVG_EXPOSURE * self.LEAGUE_DAYS - expo_sum) / days_left

        hedge = {s: w for s, w in self.HEDGE.items() if s in last_close and s not in xd_soon_all}
        hedge_w = sum(hedge.values())
        exposure = self.TARGET_EXPOSURE
        if bet_live:
            pass  # no exposure cut while the bet is live
        elif used > 0.90:
            exposure = self.EXPO_WHEN_CRITICAL
        elif used > 0.75:
            exposure = self.EXPO_WHEN_STRETCHED
        exposure = min(max(exposure, need_avg - hedge_w), 1.0 - hedge_w)

        # --- targets with hysteresis ---
        xd_soon = xd_soon_all
        idx_ret1 = idx_ret.get(key, 0.0)
        in_window = any(a <= key[5:] <= b for a, b in self.REPORT_WINDOWS)
        reacted = {s for s in held if in_window and ret1.get(s, 0.0) - idx_ret1 <= -self.REACTION_DROP
                   and volratio.get(s, 0.0) >= self.REACTION_VOLUME}
        targets, frozen = set(), set()
        for symbol in held:
            if symbol in xd_soon or symbol in hedge or symbol in bet_exits:
                continue
            limit_rank = self.EXIT_RANK_LOSING if symbol in losing else self.EXIT_RANK
            if rank.get(symbol, n + 1) <= limit_rank and symbol not in reacted:
                targets.add(symbol)
            elif symbol in losing and rt_cushion + loss_thb.get(symbol, 0.0) < self.EP_MARGIN:
                targets.add(symbol); frozen.add(symbol)
        crashed = {s for s in ret1 if ret1[s] < -self.CRASH_1D or ret5.get(s, 0.0) < -self.CRASH_5D}
        for s in ranked:
            if bet_live or len(targets) >= self.TOP_K:
                break
            if s in targets or s in too_coarse or s in self.NO_BUY or s in xd_soon or s in crashed or s in hedge:
                continue
            targets.add(s)
        targets |= set(hedge)

        exits = held - targets
        defer_buy = {s for s in targets - held - set(hedge) if ret1.get(s, 0.0) > self.DEFER_MOVE}
        defer_exit = {s for s in exits if s not in losing and s not in reacted and s not in bet_exits
                      and ret1.get(s, 0.0) < -self.DEFER_MOVE}
        plan = {
            "key": key, "targets": targets, "exits": exits, "defer_buy": defer_buy, "defer_exit": defer_exit,
            "frozen": frozen, "reacted": reacted, "rt_cushion": rt_cushion, "nav": nav, "exposure": exposure, "hedge": hedge,
            "slot": nav * exposure / self.TOP_K, "max_nav": max_nav, "dd_known": dd_known,
            "bench": bench, "bench_mdd": bench_mdd, "limit": limit, "used": used,
            "days_done": days_done, "need_avg": need_avg, "prev_close": last_close,
            "idx_prev": bench[-1] if bench else None,
            "rank": {s: rank.get(s) for s in held | targets},
            "ticks": ticks,
            "bet_live": bet_live, "bet_entry": bet_entry, "bet_exits": bet_exits, "bet_lock": bet_lock, "ret_prev": ret_prev,
            "bet_watch": bet_watch, "held": frozenset(held),
        }
        self._plans.clear()
        self._plans[key] = plan
        Moo_Manow._last_px = {}
        Moo_Manow._px_hist = {}
        Moo_Manow._guard = {"key": key, "sold": False, "checks": 0, "cushion": rt_cushion}
        Moo_Manow._bet = {"res": {}, "locked": False, "seen": set()}
        print(f"[Moo_Manow] {key}: targets {sorted(targets)} hedge {sorted(hedge)} exits {sorted(plan['exits'])} "
              f"expo {exposure:.2f} dd_known {dd_known:.2f}% limit {limit:.2f}% used {used:.0%} "
              f"days_done {days_done} need_avg {need_avg:.2f} rt_cushion {rt_cushion:.0f} frozen {sorted(frozen)} "
              f"reacted {sorted(reacted)} defer_buy {sorted(defer_buy)} defer_exit {sorted(defer_exit)} "
              f"bet live {bet_live} on {bet_on} entry {bet_entry} exits {sorted(bet_exits)} lock {bet_lock} "
              f"watch {bet_watch} ret_prev {ret_prev:.2f}%")
        return plan

    def _empty_plan(self):
        return {"key": None, "targets": set(), "exits": set(), "defer_buy": set(), "defer_exit": set(), "frozen": set(), "rt_cushion": 0.0, "nav": 0.0, "hedge": {}, "exposure": 0.0, "slot": 0.0,
                "max_nav": 0.0, "dd_known": 0.0, "bench": [], "bench_mdd": 0.0, "limit": 0.0, "used": 0.0,
                "days_done": 0, "need_avg": 0.0, "prev_close": {}, "idx_prev": None, "rank": {},
                "bet_live": False, "bet_entry": False, "bet_exits": set(), "bet_lock": False, "ret_prev": 0.0,
                "bet_watch": False, "held": frozenset()}

    def _net_sell(self, price, ticks=None):
        """Cash per share a market sell gets at `price`: one price step below the last price (the
        engine's slippage rule) less commission and VAT. Comparing the bare price against cost
        sold cheap names (BDMS, CPN: a step is 0.4-0.5% of the price) at a loss while the code
        believed it was taking a gain."""
        ticks = ticks or self.plan.get("ticks") or self.TICKS_OLD
        step = next(t for below, t in ticks if price < below)
        return (price - step) * (1 - 0.00157 * 1.07)

    def _fifo_pnl(self, lots, volume, price):
        """Realized P&L of selling `volume` shares at `price` now; the engine closes the oldest lots first."""
        net, left, pnl = self._net_sell(price), volume, 0.0
        for lot in sorted(lots, key=lambda lot: lot.buy_time):
            if left <= 0:
                break
            take = min(lot.get_actual_vol(), left)
            pnl += (net - lot.get_buy_price()) * take
            left -= take
        return pnl

    def _bet_room(self, symbol, pnl):
        """True when a bet sale with realized P&L `pnl` leaves the realized Round-Trip P&L above BET_EP_MARGIN,
        read from the engine at this moment and less the losses other bet sales in progress have reserved."""
        reserved = Moo_Manow._bet["res"]
        if pnl >= 0:
            reserved.pop(symbol, None)
            return True
        info = self.handler.get_portfolio_info()
        realized = float(info["Expected Payoff"] or 0.0) * int(info["Round-Trip Count"] or 0)
        others = sum(v for s, v in reserved.items() if s != symbol)
        if realized + others + pnl < self.BET_EP_MARGIN:
            reserved.pop(symbol, None)
            return False
        reserved[symbol] = pnl
        return True

    def _trade_bet(self, symbol, price, clock, plan, lots, held):
        """BET_NAME on a stage day (buy with every baht that comes free) and on a lock day (sell back to the hedge weight)."""
        if plan["bet_lock"] or Moo_Manow._bet["locked"]:
            sleeve = int(plan["nav"] * plan["hedge"].get(symbol, 0.0) / price) // self.LOT * self.LOT
            volume = (held - sleeve) // self.LOT * self.LOT
            if volume >= self.LOT and self._bet_room(symbol, self._fifo_pnl(lots, volume, price)):
                self._send(volume, "Sell", symbol, clock)
            return
        if clock < self.BUY_FROM:
            return
        max_w = self.BET_ALLIN_MAX_WEIGHT if (plan["bet_watch"] and self.BET_ALLIN) else self.BET_MAX_WEIGHT
        cap = int(plan["nav"] * max_w / price) // self.LOT * self.LOT
        free = self.handler.get_cash_balance() - plan["nav"] * self.BET_CASH_RESERVE
        volume = min(cap - held, int(free / (price * 1.01)) // self.LOT * self.LOT)
        if volume >= self.LOT:
            self._send(volume, "Buy", symbol, clock)

    @staticmethod
    def _max_dd(closes):
        peak = trough = None
        dd = 0.0
        for c in closes:
            if peak is None or c > peak:
                peak = trough = c
            elif c < trough:
                trough = c
            if peak:
                dd = max(dd, (peak - trough) / peak * 100)
        return dd

    @staticmethod
    def _add_days(date, n):
        """Calendar-date arithmetic without importing datetime: crude but only used for a few days."""
        y, m, d = int(date[:4]), int(date[5:7]), int(date[8:10])
        days_in = [31, 29 if y % 4 == 0 else 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31]
        d += n
        while d > days_in[m - 1]:
            d -= days_in[m - 1]; m += 1
            if m > 12:
                m = 1; y += 1
        return f"{y:04d}-{m:02d}-{d:02d}"

    @staticmethod
    def _oldest_whole_lots(lots, want, limit):
        """(shares, highest unit cost) of the oldest lots whose total first reaches `want`
        without passing `limit` (at least one lot). The engine sells FIFO, so selling exactly
        this many closes those lots in full and each one counts as a Round-Trip."""
        total, top_cost = 0, 0.0
        for lot in sorted(lots, key=lambda lot: lot.buy_time):
            if total and total + lot.get_actual_vol() > limit:
                break
            total += lot.get_actual_vol()
            top_cost = max(top_cost, lot.get_buy_price())
            if total >= want:
                break
        return total, top_cost

    # ------------------------------------------------------------------ intraday guard
    @staticmethod
    def _price_at(symbol, clock, max_age=30):
        """Latest price of `symbol` stamped at or before `clock`, if it is at most `max_age`
        minutes old; None otherwise."""
        hist = Moo_Manow._px_hist.get(symbol)
        if not hist:
            return None
        clocks, prices = hist
        i = len(clocks) - 1
        while i >= 0 and clocks[i] > clock:
            i -= 1
        if i < 0:
            return None
        c = clocks[i]
        age = (int(clock[:2]) - int(c[:2])) * 60 + int(clock[3:]) - int(c[3:])
        return prices[i] if age <= max_age else None

    def _check_guard(self, clock):
        """At this symbol's clock, estimate today's SET50 close from constituent prices stamped
        at or before that clock and our NAV from the same prices; sell everything if the
        end-of-day drawdown would breach the competition limit."""
        plan = self.plan
        guard = Moo_Manow._guard
        if guard["sold"] or plan["bet_live"] or plan["idx_prev"] is None or not plan["bench"]:
            return  # (no forced sale while the endgame bet is live)
        guard["checks"] += 1
        wsum, rsum, snapshot = 0.0, 0.0, {}
        for s, w in self.INDEX_W.items():
            px = self._price_at(s, clock)
            prev = plan["prev_close"].get(s)
            if px is None or not prev or prev <= 0:
                continue
            snapshot[s] = px
            wsum += w
            rsum += w * (px / prev - 1)
        if wsum < 0.7:
            return  # the heavy names have not reached this clock yet (tick-number ordering)
        idx_now = plan["idx_prev"] * (1 + rsum / wsum)
        limit_now = 1.5 * self._max_dd(plan["bench"] + [idx_now])
        nav_now = self.handler.get_cash_balance()
        for row in self.handler.get_all_stocks_info():
            s = row["Symbol"]
            px = snapshot.get(s) or self._price_at(s, clock, max_age=120) or row["Market Price"]
            nav_now += row["Actual Volume"] * px
        if not nav_now or not plan["max_nav"]:
            return
        dd_now = (plan["max_nav"] - nav_now) / plan["max_nav"] * 100
        day_loss = (plan["nav"] - nav_now) / plan["nav"] * 100 if plan["nav"] else 0.0
        if limit_now > 0 and dd_now > self.GUARD_FRAC * limit_now and day_loss > self.GUARD_MIN_DAY_LOSS:
            guard["sold"] = True
            print(f"[Moo_Manow] GUARD: dd {dd_now:.2f}% > {self.GUARD_FRAC:.0%} of limit {limit_now:.2f}% "
                  f"(index proxy {idx_now:.2f}, day loss {day_loss:.2f}%) -> selling all")

    # ------------------------------------------------------------------ per tick
    def on_data(self, bar):
        symbol = bar["ShareCode"]
        price = bar["Close"]
        clock = str(bar["Timestamp"])[11:16]
        if price > 0:
            Moo_Manow._last_px[symbol] = price
            hist = Moo_Manow._px_hist.get(symbol)
            if hist is None:
                Moo_Manow._px_hist[symbol] = ([clock], [price])
            elif hist[0][-1] == clock:
                hist[1][-1] = price
            else:
                hist[0].append(clock); hist[1].append(price)
        plan = self.plan
        if plan["bet_watch"] and not Moo_Manow._bet["locked"]:
            # Checked on every call, whichever symbol it is for: the engine re-marks the NAV after every tick. Not
            # before the holdings' opening prints have been marked (the engine marks a tick after its on_data call):
            # until then the NAV is still Thursday's close, and a lock on it would sell after a gap down. (A holding
            # with no print at all is not waited for past 10:01.)
            seen = Moo_Manow._bet["seen"]
            if self.BET_NAME in seen and (plan["held"] <= seen or clock >= "10:01"):
                ret_now = self.handler.get_roi()
                if ret_now >= self.BET_INTRADAY_LOCK:
                    Moo_Manow._bet["locked"] = True
                    print(f"[Moo_Manow] INTRADAY LOCK: Total Return {ret_now:.3f}% >= {self.BET_INTRADAY_LOCK}% "
                          f"at {symbol} {bar['Timestamp']} -> selling {self.BET_NAME} back to its hedge weight")
            seen.add(symbol)
        is_target = symbol in plan["targets"]
        if not is_target and symbol not in plan["exits"]:
            return

        if price > 0:
            if self.prev_px is not None and price != self.prev_px:
                self.level = 1 if price > self.prev_px else -1
            self.prev_px = price
        self.ticks += 1
        # Every Nth tick, plus every tick whose last price is on the right side for the order in hand.
        working = self.wait_side is not None and self.level == (1 if self.wait_side == "Sell" else -1)
        if self.ticks % self.ACT_EVERY_N_TICKS and not working:
            return
        # Continuous trading only: skip the auctions and the midday break.
        if not (self.SELL_FROM <= clock < self.MORNING_END or self.AFTERNOON_START <= clock < self.LAST_ORDER):
            return
        if not price > 0:
            return

        if clock >= self.GUARD_FROM and self.ticks % (self.ACT_EVERY_N_TICKS * 3) == 0:
            self._check_guard(clock)

        self._touched = False
        self._trade(symbol, price, clock, plan, is_target)
        if not self._touched:
            self.wait_side = None  # nothing left to do: back to the every-Nth-tick cadence

    def _send(self, volume, side, symbol, clock, urgent=False):
        """Place a market order now if the last price is on the favourable side (upper level for a
        sell, lower for a buy), the wait has run out, or the order is urgent; otherwise keep it
        in hand for the next favourable tick. Returns True when the order was placed."""
        self._touched = True
        if self.wait_side != side:
            self.wait_side, self.wait_from = side, clock
        if not urgent and clock < self.NO_WAIT_FROM and self.level != (1 if side == "Sell" else -1):
            waited = (int(clock[:2]) - int(self.wait_from[:2])) * 60 + int(clock[3:]) - int(self.wait_from[3:])
            if waited < self.SIDE_PATIENCE_MIN:
                return False
        self.wait_from = clock
        self.handler.create_order_at_market(volume, side, symbol)
        return True

    def _trade(self, symbol, price, clock, plan, is_target):
        lots = self.handler.get_stock_by_symbol(symbol)
        held = sum(lot.get_actual_vol() for lot in lots)

        if not is_target or self.day_done or Moo_Manow._guard["sold"]:
            if symbol in plan["defer_exit"] and not self.day_done and not Moo_Manow._guard["sold"]:
                return
            if held >= self.LOT:
                if symbol in plan["bet_exits"] and not Moo_Manow._guard["sold"]:
                    # Endgame bet: a holding sold to fund it goes only while Expected Payoff stays positive at this price.
                    if not self._bet_room(symbol, self._fifo_pnl(lots, held, price)):
                        return
                if Moo_Manow._guard["sold"] and is_target and not self.day_done:
                    # Emergency de-risk: winners go first; a loser is sold only while the realized
                    # Round-Trip P&L would stay positive (Expected Payoff > 0 is a qualification rule).
                    cost = sum(lot.get_buy_price() * lot.get_actual_vol() for lot in lots) / held
                    pnl = (self._net_sell(price) - cost) * held
                    if pnl < 0 and Moo_Manow._guard["cushion"] + pnl < self.EP_MARGIN:
                        return
                    Moo_Manow._guard["cushion"] += pnl
                self._send(held, "Sell", symbol, clock, urgent=Moo_Manow._guard["sold"])
            elif symbol in plan["bet_exits"]:
                Moo_Manow._bet["res"].pop(symbol, None)  # sold: the engine's realized P&L carries its loss from here
            return

        if symbol == self.BET_NAME and (plan["bet_entry"] or plan["bet_lock"] or Moo_Manow._bet["locked"]
                                        or (plan["bet_watch"] and self.BET_ALLIN)):
            self._trade_bet(symbol, price, clock, plan, lots, held)
            return

        if plan["bet_watch"] and symbol in self.BET_ALLIN:
            # All-in cut: sell only out of the oldest lot (the engine sells FIFO by buy time) and leave 100 shares in it.
            if lots:
                oldest = min(lots, key=lambda lot: lot.buy_time)
                volume = (oldest.get_actual_vol() - self.LOT) // self.LOT * self.LOT
                # the no-lot-closed condition that lets this sale skip the EP check; checked, not assumed
                if volume >= self.LOT and oldest.get_actual_vol() - volume >= self.LOT:
                    self._send(volume, "Sell", symbol, clock)
            return

        if self.target_volume is None:
            value = plan["nav"] * plan["hedge"][symbol] if symbol in plan["hedge"] else plan["slot"]
            self.target_volume = int(value / price) // self.LOT * self.LOT

        if self.tp_goal_held is not None:
            if held > self.tp_goal_held:
                self._send(held - self.tp_goal_held, "Sell", symbol, clock)
                return
            self.tp_goal_held = None

        if held >= self.LOT:
            cost = sum(lot.get_buy_price() * lot.get_actual_vol() for lot in lots) / held
            if price <= cost * (1 - self.STOP_LOSS):
                loss = (self._net_sell(price) - cost) * held
                if plan["rt_cushion"] + loss >= self.EP_MARGIN:
                    if self._send(held, "Sell", symbol, clock):
                        self.day_done = True
                    return
            if (not self.took_profit and plan["rt_cushion"] < self.TAKE_PROFIT_UNTIL_CUSHION
                    and not plan["bet_live"]  # the bet's sales may dip the cushion; winners are kept for the upside
                    and symbol not in plan["hedge"]
                    and held >= self.target_volume * self.TAKE_PROFIT_MIN_BUILT
                    and price >= cost * (1 + self.TAKE_PROFIT)):
                volume, top_cost = self._oldest_whole_lots(lots, held * self.TAKE_PROFIT_FRACTION,
                                                           held * self.TAKE_PROFIT_MAX_FRACTION)
                if volume >= self.LOT and self._net_sell(price) > top_cost:
                    if self._send(volume, "Sell", symbol, clock):
                        self.took_profit = True
                        self.tp_goal_held = held - volume
                    return

        if clock < self.BUY_FROM or symbol in plan["frozen"] or (symbol in plan["defer_buy"] and held < self.LOT):
            return
        # Only when this morning's plan cut the exposure target (drawdown budget stretched) is a
        # position trimmed down to its target; a target that merely shrank with NAV is left alone,
        # since selling into a falling market books losing Round-Trips for nothing.
        if plan["exposure"] < self.TARGET_EXPOSURE - 0.05 and held >= self.LOT:
            excess = held - self.target_volume
            if excess >= max(self.LOT, self.target_volume * self.TOP_UP_GAP):
                volume, top_cost = self._oldest_whole_lots(lots, excess, excess)
                if volume >= self.LOT and self._net_sell(price) > top_cost:
                    self._send(volume, "Sell", symbol, clock)
                return
        if plan["bet_live"]:
            return  # from the first stage on nothing but the bet itself is bought
        missing = (self.target_volume - held) // self.LOT * self.LOT
        if missing < max(self.LOT, self.target_volume * self.TOP_UP_GAP):
            return
        affordable = int(self.handler.get_cash_balance() / (price * 1.01)) // self.LOT * self.LOT
        max_lot = max(self.LOT, int(self.target_volume * self.MAX_BUY_FRACTION) // self.LOT * self.LOT)
        volume = min(missing, affordable, max_lot)
        if volume >= self.LOT:
            self._send(volume, "Buy", symbol, clock)
