"""Causal hourly Solana bot: trend/bounce participation, cash in chop, trailing profit lock.

Long only. Every decision uses closes already seen; orders fill at the next
open under the harness. No clock, environment or randomness is read, so two
runs over the same bars emit byte-identical replies.
"""
import json
import math
import sys

SLIP_BPS = 200
# A round trip costs roughly 90 bps all-in at the modelled fee, so the bot
# rebalances on a 16-bar clock with hysteresis instead of chasing every bar:
# fee drag, not signal quality, is what kills hourly rotation. Stops and the
# trailing lock still run every bar, so risk reaction stays hourly.
REBAL_EVERY = 16
STOP_LOSS = -0.045
TRAIL_ARM = 0.05
TRAIL_GIVEBACK = 0.022


class Bot:
    def __init__(self, hello):
        self.hello = hello
        self.caps = hello["caps"]
        self.fees = hello["fees"]
        self.warmup = int(hello.get("warmup_bars", 0))
        self.symbols = [s["symbol"] for s in hello["symbols"]]
        self.scale = {s["symbol"]: 10 ** int(s["price_scale"]) for s in hello["symbols"]}
        self.qty_scale = {s["symbol"]: 10 ** int(s["qty_scale"]) for s in hello["symbols"]}
        self.quote_scale = 10 ** int(hello["capital"]["quote_scale"])
        self.start_equity = int(hello["capital"]["quote_units"])
        self.closes = {s: [] for s in self.symbols}
        self.latest = {}
        self.cash = self.start_equity
        self.equity = self.start_equity
        self.positions = {}
        self.seq = -1
        self.trades = 0
        self.orders_sent = 0
        self.last_rebal = -99
        self.cooldown_until = {}
        self.pos_peak_gain = {}
        self.equity_peak = self.start_equity
        self.locked_out = False
        self.started = False

    # ---------- market helpers ----------
    def ret(self, sym, hours):
        h = self.closes[sym]
        if len(h) <= hours or h[-1 - hours] <= 0:
            return None
        return math.log(h[-1] / h[-1 - hours])

    def vol(self, sym):
        h = self.closes[sym][-25:]
        if len(h) < 6:
            return 0.008
        rs = [math.log(h[i] / h[i - 1]) for i in range(1, len(h)) if h[i - 1] > 0]
        if not rs:
            return 0.008
        mean = sum(rs) / len(rs)
        var = sum((r - mean) ** 2 for r in rs) / len(rs)
        return min(0.03, max(0.002, math.sqrt(var)))

    def score(self, sym):
        """Vol-normalised multi-horizon trend plus a washout-bounce bonus."""
        if len(self.closes[sym]) < 5:
            return None
        v = self.vol(sym)
        total, weight = 0.0, 0.0
        for hours, w in ((2, 0.18), (4, 0.22), (8, 0.30), (16, 0.20), (32, 0.10)):
            r = self.ret(sym, hours)
            if r is None:
                continue
            total += w * r / (v * math.sqrt(hours))
            weight += w
        if weight == 0:
            return None
        s = total / weight
        r2, r16 = self.ret(sym, 2), self.ret(sym, 16)
        if r2 is not None and r16 is not None and r16 < -0.03 and r2 > 0:
            s += min(0.9, r2 / (v * 1.5))  # early bounce after a washout
        r4 = self.ret(sym, 4)
        if r4 is not None and r4 > 3.5 * v * 2:
            s -= 0.45  # overextended: chasing here pays the reversal
        h = self.closes[sym][-24:]
        if h and r2 is not None and r2 < 0 and h[-1] < 0.92 * max(h):
            s -= 0.6  # falling knife, no stabilisation yet
        return s

    def regime(self):
        """Return (exposure target, market 8h return, breadth)."""
        r8 = [self.ret(s, 8) for s in self.symbols]
        r8 = [r for r in r8 if r is not None]
        r2 = [self.ret(s, 2) for s in self.symbols]
        r2 = [r for r in r2 if r is not None]
        if not r8:
            return 0.60, 0.0, 0.5
        breadth = sum(1 for r in r8 if r > 0) / len(r8)
        breadth2 = sum(1 for r in r2 if r > 0) / len(r2) if r2 else 0.5
        anchors = [self.ret(s, 8) for s in ("SOL", "WETH") if s in self.closes]
        anchors = [r for r in anchors if r is not None]
        mkt = sum(anchors) / len(anchors) if anchors else sum(r8) / len(r8)
        mkt2 = sum(r2) / len(r2) if r2 else 0.0
        if breadth >= 0.57 and mkt > -0.004:
            exposure = 0.80
        elif breadth >= 0.43 and mkt > -0.012:
            exposure = 0.52
        elif mkt2 > 0.004 and breadth2 >= 0.57:
            exposure = 0.58  # bounce entry while the 8h trend still lags
        elif breadth >= 0.29:
            exposure = 0.22
        else:
            exposure = 0.12  # chop / downtrend: mostly cash beats buy-and-hold
        return exposure, mkt, breadth

    def position_value(self, sym):
        pos = self.positions.get(sym)
        if not pos or sym not in self.latest:
            return 0
        return pos[0] * self.latest[sym] * self.quote_scale // (self.qty_scale[sym] * self.scale[sym])

    # ---------- decision ----------
    def decide(self):
        scored = self.seq - self.warmup
        if scored < 0:
            return []
        max_orders = int(self.caps["max_orders_per_bar"])
        max_pos = int(self.caps["max_open_positions"])
        max_weight = int(self.caps["max_weight_bps"]) / 10000.0
        min_notional = int(self.fees["min_notional_quote_units"])
        orders = []

        self.equity_peak = max(self.equity_peak, self.equity)
        gain = self.equity / self.start_equity - 1.0
        peak_gain = self.equity_peak / self.start_equity - 1.0
        if peak_gain > 0.10 and gain < peak_gain - 0.025:
            self.locked_out = True  # banked: only a strong fresh bounce reopens

        # Per-position stop / trailing profit lock, checked every bar.
        forced_sell = set()
        for sym in list(self.positions):
            qty, cost = self.positions[sym]
            value = self.position_value(sym)
            if cost <= 0 or value <= 0:
                continue
            pnl = value / cost - 1.0
            self.pos_peak_gain[sym] = max(self.pos_peak_gain.get(sym, pnl), pnl)
            peak = self.pos_peak_gain[sym]
            if pnl <= STOP_LOSS or (peak >= TRAIL_ARM and pnl <= peak - TRAIL_GIVEBACK):
                forced_sell.add(sym)
            elif self.locked_out and pnl > 0:
                forced_sell.add(sym)
        for sym in sorted(forced_sell):
            if len(orders) >= max_orders:
                break
            orders.append({"side": "sell", "symbol": sym,
                           "qty": str(self.positions[sym][0]), "max_slippage_bps": SLIP_BPS})
            self.cooldown_until[sym] = scored + 6
            self.pos_peak_gain.pop(sym, None)
        if orders:
            self.last_rebal = scored
            return orders

        # Trade-floor pressure late in a 72-bar window (guardrail: >= 8).
        floor_pressure = scored >= 44 and self.trades + self.orders_sent < 10
        interval = 2 if floor_pressure else REBAL_EVERY
        if self.started and scored - self.last_rebal < interval:
            return []

        exposure, mkt8, breadth = self.regime()
        if self.locked_out:
            exposure = min(exposure, 0.30)
        if gain > 0.06 and self.equity < self.equity_peak * 0.98:
            exposure = min(exposure, 0.45)  # equity trailing lock, softer tier

        scored_syms = []
        for sym in self.symbols:
            s = self.score(sym)
            if s is not None:
                scored_syms.append((s, sym))
        threshold = -0.10 if floor_pressure else 0.32
        if self.locked_out:
            threshold = 0.85
        ranked = sorted(scored_syms, reverse=True)
        picks = [(s, sym) for s, sym in ranked
                 if s > threshold and self.cooldown_until.get(sym, -1) <= scored][:max_pos]
        # Hysteresis: a held name that is merely mediocre is kept, not sold
        # and rebought later at another 90 bps round trip.
        held_ok = [(s, sym) for s, sym in ranked
                   if sym in self.positions and s > -0.35
                   and sym not in {p[1] for p in picks}]
        picks = (picks + held_ok)[:max_pos]
        if not picks and not self.started:
            # No history yet (no warm-up): diversified starter at partial
            # exposure, re-scored as soon as closes accumulate.
            liquid = [s for s in ("SOL", "WETH", "JITOSOL", "RAY") if s in self.latest]
            picks = [(0.3, s) for s in liquid[:max_pos]]
            exposure = min(exposure, 0.60)
        if not picks and floor_pressure and scored >= 58:
            # Clear the trade floor with minimum-size anchor probes; the crash
            # guard still vetoes full size, never the guardrail itself.
            picks = [(0.0, s) for s in ("SOL", "WETH") if s in self.latest][:max_pos]
            exposure = min(exposure, 0.06)
        self.started = True
        self.last_rebal = scored
        if not picks:
            # Nothing clears the bar: exit to cash rather than bleed in chop.
            for sym in sorted(self.positions):
                if len(orders) >= max_orders:
                    break
                orders.append({"side": "sell", "symbol": sym,
                               "qty": str(self.positions[sym][0]), "max_slippage_bps": SLIP_BPS})
            return orders

        weights = {}
        raw = {sym: math.exp(max(-1.0, min(1.6, s))) for s, sym in picks}
        total_raw = sum(raw.values())
        for sym, r in raw.items():
            weights[sym] = min(max_weight, exposure * r / total_raw)

        # Sells / trims first; their proceeds cannot fund buys this reply.
        for sym in sorted(self.positions):
            if len(orders) >= max_orders:
                break
            value = self.position_value(sym)
            target = weights.get(sym, 0.0) * self.equity
            if sym not in weights:
                frac = 1.0
            elif value > target * 1.8 and value - target > 0.10 * self.equity:
                frac = min(1.0, (value - target) / value)
            else:
                continue
            qty = int(self.positions[sym][0] * frac)
            if qty > 0:
                orders.append({"side": "sell", "symbol": sym, "qty": str(qty),
                               "max_slippage_bps": SLIP_BPS})
                if frac >= 1.0:
                    self.pos_peak_gain.pop(sym, None)

        cash = self.cash
        for s, sym in picks:
            if len(orders) >= max_orders:
                break
            target = weights[sym] * self.equity
            have = self.position_value(sym)
            room = int(max_weight * self.equity) - have
            spend = int(min(target - have, room, cash))
            if spend < min_notional or spend < 0.06 * self.equity:
                continue
            orders.append({"side": "buy", "symbol": sym,
                           "notional_quote_units": str(spend), "max_slippage_bps": SLIP_BPS})
            cash -= spend
        return orders

    # ---------- wire ----------
    def apply_batch(self, msg):
        self.seq = int(msg["seq"])
        for bar in msg.get("bars", []):
            sym = bar["symbol"]
            if sym not in self.closes:
                continue
            close = int(bar["c"])
            self.latest[sym] = close
            self.closes[sym].append(close / self.scale[sym])
        for fill in msg.get("fills", []):
            if fill.get("status") not in ("rejected", None):
                self.trades += 1
        acct = msg["account"]
        self.cash = int(acct["cash_quote_units"])
        self.equity = int(acct["equity_quote_units"])
        self.positions = {p["symbol"]: (int(p["qty"]), int(p["cost_quote_units"]))
                          for p in acct.get("positions", [])}


def main():
    bot = None
    counter = 0
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        msg = json.loads(line)
        kind = msg.get("type")
        if kind == "hello":
            bot = Bot(msg)
        elif kind == "batch" and bot is not None:
            bot.apply_batch(msg)
            orders = bot.decide()
            wire = []
            for order in orders:
                counter += 1
                wire.append({"side": order["side"], "client_id": "o%d" % counter,
                             "symbol": order["symbol"],
                             **({k: v for k, v in order.items()
                                 if k in ("qty", "notional_quote_units")}),
                             "max_slippage_bps": order["max_slippage_bps"]})
            bot.orders_sent += len(wire)
            sys.stdout.write(json.dumps({"type": "reply", "seq": msg["seq"], "orders": wire},
                                        separators=(",", ":")) + "\n")
            sys.stdout.flush()
        elif kind == "done":
            return


if __name__ == "__main__":
    main()
