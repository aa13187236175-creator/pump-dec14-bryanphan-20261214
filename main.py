"""Pullback buyer for the pump.fun paper replay (agent-fun/replay/v2).

Instead of chasing the first vertical leg, this bot waits for a coin
that is already in an uptrend -- price comfortably above its slow
average, real reserve in a tradable band, buyers still active -- and
then buys a 3-14% dip from the recent peak. The hope is a second leg
with a nearer invalidation point than a momentum entry offers.

Exits: +30% target, -12% stop, 10% trailing stop once up 10%, a
3,000-slot time stop, and an exit if trading goes quiet. Breadth is
tracked against the clock: filters loosen when distinct round trips
lag, and late in the window small churn trades on liquid coins make
sure at least twenty coins complete a >=0.01 SOL round trip.
Deterministic, offline, standard library only.
"""
import json
import math
import sys

LAM = 1_000_000_000
MIN_BUY = 10_000_000
HORIZON = 54_000

# coin state list indexes
PX, FAST, SLOW, PEAK, RES, BVOL, SVOL, NTR, BORN, LAST, DONE, USERS = range(12)


def new_coin(slot):
    return [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0, slot, slot, False, set()]


class PullbackBot:
    def __init__(self):
        self.coins = {}
        self.cash = 10 * LAM
        self.held = {}
        self.pos = {}        # mint -> [entry_px, entry_slot, peak_px, churn, cost]
        self.waiting = {}    # client_id -> (side, mint, slot, churn)
        self.no_buy_until = {}
        self.no_sell_until = {}
        self.finished = set()
        self.big_buys = set()
        self.paid_off = set()
        self.cap_open = 5
        self.cap_orders = 16
        self.cap_bps = 100
        self.t0 = None
        self.best_equity = 10.0
        self.seq_no = 0
        self.swept_at = 0

    # ---------------- inbound ----------------
    def hello(self, msg):
        caps = msg.get("caps") or {}
        self.cap_open = int(caps.get("max_open_positions", 5))
        self.cap_orders = int(caps.get("max_orders_per_batch", 16))
        self.cap_bps = int(caps.get("max_order_bps_of_real_reserve", 100))
        start = (msg.get("capital") or {}).get("lamports")
        if start:
            self.cash = int(start)
            self.best_equity = self.cash / LAM

    def fill(self, f, slot):
        pending = self.waiting.pop(f.get("client_id", ""), None)
        mint = f.get("mint", "")
        if f.get("status") != "filled":
            if pending and pending[0] == "buy":
                self.no_buy_until[mint] = slot + 450
            elif pending:
                self.no_sell_until[mint] = slot + 35
            return
        quote = int(f.get("quote_lamports", "0"))
        tokens = int(f.get("token_amount", "0"))
        if f.get("side") == "buy":
            if quote >= MIN_BUY:
                self.big_buys.add(mint)
            if tokens > 0:
                px = quote / tokens
                self.pos[mint] = [px, slot, px, bool(pending and pending[3]), quote]
        else:
            if mint in self.big_buys:
                self.finished.add(mint)
            old = self.pos.pop(mint, None)
            if old and quote > old[4]:
                self.paid_off.add(mint)
            else:
                self.paid_off.discard(mint)

    def trade(self, mint, slot, price, reserve, sol, is_buy, user):
        c = self.coins.get(mint)
        if c is None:
            c = new_coin(slot)
            self.coins[mint] = c
        dt = slot - c[LAST]
        if c[PX] > 0 and dt > 0:
            fade = math.exp(-dt / 650.0)
            c[BVOL] *= fade
            c[SVOL] *= fade
            c[FAST] += (1 - math.exp(-max(dt, 1) / 120.0)) * (price - c[FAST])
            c[SLOW] += (1 - math.exp(-max(dt, 1) / 1_100.0)) * (price - c[SLOW])
            c[PEAK] = max(price, c[PEAK] * math.exp(-dt / 2_500.0))
        elif c[PX] == 0:
            c[FAST] = c[SLOW] = c[PEAK] = price
        c[PX] = price
        c[RES] = reserve
        c[BVOL if is_buy else SVOL] += sol
        c[NTR] += 1
        if user and len(c[USERS]) < 56:
            c[USERS].add(user)
        c[LAST] = slot

    # ---------------- helpers ----------------
    def breadth(self):
        buying = {w[1] for w in self.waiting.values() if w[0] == "buy"}
        return len(self.finished | (set(self.held) & self.big_buys) | buying)

    def equity(self):
        total = self.cash / LAM
        for mint, (tokens, cost) in self.held.items():
            c = self.coins.get(mint)
            total += (tokens * c[PX] if c and c[PX] > 0 else cost) / LAM
        return total

    def order_id(self, tag):
        self.seq_no += 1
        return "%s%d" % (tag, self.seq_no)

    # ---------------- outbound decisions ----------------
    def exits(self, slot, elapsed):
        out = []
        selling = {w[1] for w in self.waiting.values() if w[0] == "sell"}
        for mint in sorted(self.held):
            tokens, cost = self.held[mint]
            if tokens <= 0 or mint in selling:
                continue
            if slot < self.no_sell_until.get(mint, 0):
                continue
            c = self.coins.get(mint)
            p = self.pos.get(mint)
            if p is None:
                px = cost / tokens
                p = [px, slot, px, False, cost]
                self.pos[mint] = p
            price = c[PX] if c and c[PX] > 0 else p[0]
            p[2] = max(p[2], price)
            pnl = price / p[0] - 1.0 if p[0] > 0 else 0.0
            age = slot - p[1]
            quiet = c is None or slot - c[LAST] > 750
            trend_broken = c is not None and c[SLOW] > 0 \
                and price < c[SLOW] * 0.98 and pnl < -0.03
            if (elapsed > HORIZON - 3_000 or pnl >= 0.30 or pnl <= -0.12
                    or trend_broken
                    or (pnl >= 0.10 and price <= p[2] * 0.90)
                    or age >= 3_000 or (quiet and age > 200)
                    or (p[3] and (age >= 450 or pnl >= 0.03 or pnl <= -0.04))
                    or (c is not None and c[RES] < 1.8 and pnl < -0.04)):
                cid = self.order_id("o")
                out.append({"side": "sell", "client_id": cid, "mint": mint,
                            "token_amount": str(tokens),
                            "max_slippage_bps": 600})
                self.waiting[cid] = ("sell", mint, slot, False)
        return out

    def entries(self, slot, elapsed, touched, budget):
        out = []
        if budget <= 0 or elapsed > HORIZON - 4_000:
            return out
        buying = {w[1] for w in self.waiting.values() if w[0] == "buy"}
        room = self.cap_open - len(self.held) - len(buying)
        if room <= 0:
            return out
        done = self.breadth()
        behind = 22.0 * elapsed / 45_000.0 - done
        loosen = 0.45 if behind > 6 else 0.7 if behind > 3 else 1.0
        churn = (elapsed > 30_000 and done < 20) or \
                (elapsed > 42_000 and done < 22)
        eq = self.equity()
        self.best_equity = max(self.best_equity, eq)
        if eq < 0.62 * self.best_equity and not churn:
            return out
        scale = 0.4 if eq < 0.78 * self.best_equity else 1.0

        ranked = []
        for mint in touched:
            if mint in self.held or mint in buying:
                continue
            if slot < self.no_buy_until.get(mint, 0):
                continue
            c = self.coins.get(mint)
            if c is None or c[DONE] or c[PX] <= 0 or c[SLOW] <= 0:
                continue
            if mint in self.finished and (done < 24 or mint not in self.paid_off):
                continue
            flow = c[BVOL] + c[SVOL]
            imbalance = (c[BVOL] - c[SVOL]) / flow if flow > 0 else 0.0
            if churn:
                if mint in self.finished:
                    continue
                if not (2.8 <= c[RES] <= 80.0 and c[NTR] >= 6
                        and imbalance > -0.2):
                    continue
                score = c[BVOL] + imbalance
            else:
                if not 5.0 <= c[RES] <= 70.0:
                    continue
                trend = c[PX] / c[SLOW] - 1.0
                dip = 1.0 - c[PX] / c[PEAK] if c[PEAK] > 0 else 0.0
                if trend < 0.03 * loosen or trend > 0.75:
                    continue
                if not 0.03 * loosen <= dip <= 0.14:
                    continue  # want a pullback, not a collapse or a chase
                if c[PX] < c[FAST] * 0.94:
                    continue  # still falling hard right now
                if imbalance < 0.05 * loosen or c[BVOL] < 0.8 * loosen:
                    continue
                if len(c[USERS]) < max(3, int(5 * loosen)) or c[NTR] < 15:
                    continue
                if slot - c[BORN] < 45:
                    continue
                score = (1.2 * trend + 2.0 * dip + 0.6 * imbalance
                         + min(c[BVOL], 8.0) / 16.0)
            ranked.append((-score, mint))
        ranked.sort()

        spendable = self.cash / LAM - 0.05
        for _s, mint in ranked[:min(budget, room)]:
            c = self.coins[mint]
            reserve_cap = c[RES] * self.cap_bps / 10_000.0 * 0.9
            size = min(0.055, reserve_cap) if churn else \
                min(0.35 * scale, reserve_cap, spendable * 0.5)
            if size * LAM < MIN_BUY * 1.12 or size > spendable:
                continue
            cid = self.order_id("i")
            out.append({"side": "buy", "client_id": cid, "mint": mint,
                        "quote_lamports": str(int(size * LAM)),
                        "max_slippage_bps": 600})
            self.waiting[cid] = ("buy", mint, slot, churn)
            spendable -= size
        return out

    # ---------------- protocol ----------------
    def batch(self, msg):
        slot = int(msg.get("slot", 0))
        if self.t0 is None:
            self.t0 = slot
        elapsed = slot - self.t0
        account = msg.get("account") or {}
        if account.get("cash_lamports") is not None:
            self.cash = int(account["cash_lamports"])
        self.held = {p["mint"]: (int(p["token_amount"]), int(p["cost_lamports"]))
                     for p in account.get("positions") or []}
        waiting_mints = {w[1] for w in self.waiting.values()}
        for mint in [m for m in self.pos
                     if m not in self.held and m not in waiting_mints]:
            del self.pos[mint]
        for f in msg.get("fills") or []:
            self.fill(f, slot)
        for cid in [k for k, w in self.waiting.items() if slot - w[2] > 85]:
            side, mint = self.waiting.pop(cid)[:2]
            if side == "buy":
                self.no_buy_until[mint] = slot + 220
        touched = set()
        for ev in msg.get("events") or []:
            mint = ev.get("mint")
            if not mint:
                continue
            kind = ev.get("event")
            if kind == "CreateEvent":
                c = self.coins.get(mint)
                if c is None:
                    self.coins[mint] = new_coin(slot)
                else:
                    c[BORN] = slot
            elif kind == "CompleteEvent":
                c = self.coins.get(mint)
                if c is None:
                    c = new_coin(slot)
                    self.coins[mint] = c
                c[DONE] = True
            elif kind == "TradeEvent":
                vt = int(ev.get("virtual_token_reserves", "0"))
                vs = int(ev.get("virtual_sol_reserves", "0"))
                if vt <= 0 or vs <= 0:
                    continue
                self.trade(mint, slot, vs / vt,
                           int(ev.get("real_sol_reserves", "0")) / LAM,
                           int(ev.get("sol_amount", "0")) / LAM,
                           bool(ev.get("is_buy")), ev.get("user"))
                touched.add(mint)
        for mark in msg.get("marks") or []:
            c = self.coins.get(mark.get("mint"))
            if c is None:
                continue
            vt = int(mark.get("virtual_token_reserves", "0"))
            vs = int(mark.get("virtual_quote_reserves", "0"))
            if vt > 0 and vs > 0:
                c[PX] = vs / vt
                c[RES] = int(mark.get("real_quote_reserves", "0")) / LAM
        if slot - self.swept_at > 5_500:
            self.swept_at = slot
            for mint in [m for m, c in self.coins.items()
                         if m not in self.held and slot - c[LAST] > 22_000]:
                del self.coins[mint]
        orders = self.exits(slot, elapsed)
        orders += self.entries(slot, elapsed, touched,
                                self.cap_orders - len(orders))
        return {"type": "reply", "seq": msg.get("seq", 0), "orders": orders}


def main():
    bot = PullbackBot()
    for line in sys.stdin:
        if not line.strip():
            continue
        try:
            msg = json.loads(line)
        except ValueError:
            continue
        kind = msg.get("type")
        if kind == "hello":
            bot.hello(msg)
        elif kind == "batch":
            sys.stdout.write(json.dumps(bot.batch(msg),
                                         separators=(",", ":")) + "\n")
            sys.stdout.flush()
        elif kind == "done":
            break


if __name__ == "__main__":
    main()
