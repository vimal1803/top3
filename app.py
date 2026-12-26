"""Alpha Aggressor, simple edition: one fixed rule, a web page and a JSON API, always on the latest prices.

Gives only the new buy recommendations (top 3), nothing else.
Rule: buy "Strong Buy" and "Neutral" names; sell when the close drops below EMA5; once a trade is up 5% trail a
stop at 3x the name's daily volatility; initial stop 6% below entry; 3 holdings; 5-day cooldown after a stop; 0.15% cost.

Run locally:  pip install -r requirements.txt && python app.py    (http://127.0.0.1:8300)
Render:       see DEPLOY.md
"""
import os
import sys
import threading
import time
import traceback
from datetime import date, datetime, timedelta, timezone

APP_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, APP_DIR)
DATA_DIR = os.environ.get("DATA_DIR") or APP_DIR
os.makedirs(DATA_DIR, exist_ok=True)
os.chdir(DATA_DIR)

import numpy as np
import pandas as pd
from flask import Flask, Response, jsonify, request, send_file

import backtest_signals as bs
import backtest_web as w

RULES = dict(entry=["buy", "neu"], use_trail=True, trail=5, stop_mode="vol", stop_dist=3, arm=5, init_stop=6,
             cooldown=5, slots=3, cost=0.15, velocity=0.4, buy_zone=1.05)
IST = timezone(timedelta(hours=5, minutes=30))
READY = (16, 15)                       # NSE closes 15:30 IST; Yahoo's final bar is dependable by 16:15
RETRY_MIN = 20
NAMES = {
    "BANKBEES.NS": "Nippon India Bank BeES", "PSUBNKBEES.NS": "Nippon India PSU Bank BeES", "ITBEES.NS": "Nippon India IT BeES",
    "PHARMABEES.NS": "Nippon India Pharma BeES", "AUTOIETF.NS": "ICICI Pru Nifty Auto ETF", "FMCGIETF.NS": "ICICI Pru Nifty FMCG ETF",
    "METALIETF.NS": "ICICI Pru Nifty Metal ETF", "CONSUMBEES.NS": "Nippon India Consumption ETF", "MOREALTY.NS": "Motilal Nifty Realty ETF",
    "INFRABEES.NS": "Nippon India Infra BeES", "CPSEETF.NS": "CPSE ETF", "OIL.NS": "Oil India (a share, not an ETF)",
    "MODEFENCE.NS": "Motilal Nifty Defence ETF", "ALPHA.NS": "Kotak Nifty Alpha 50 ETF", "MOMENTUM.NS": "Motilal Momentum 30 ETF",
    "MIDCAPETF.NS": "Mirae Midcap 150 ETF", "EVINDIA.NS": "Mirae Nifty EV ETF"}

app = Flask(__name__)
ST = dict(result=None, running=False, step="", error=None, last_try=0.0, started=False)
LOCK = threading.Lock()


# ------------------------------------------------------------------ data freshness
def expected_session(now=None):
    now = now or datetime.now(IST)
    d = now.date()
    if (now.hour, now.minute) < READY:
        d -= timedelta(days=1)
    while d.weekday() >= 5:
        d -= timedelta(days=1)
    return d


def local_last():
    if not os.path.exists(bs.PRICES):
        return None
    try:
        return pd.read_csv(bs.PRICES, usecols=[0], index_col=0, parse_dates=True).index[-1].date()
    except Exception:
        return None


def download():
    import yfinance as yf
    err = None
    for attempt in range(3):
        try:
            raw = yf.download(bs.TICKERS + [bs.BENCH, bs.VIX], period="8y", interval="1d", progress=False, threads=True, auto_adjust=False)
            close, vol = raw["Close"], raw["Volume"]
            now = datetime.now(IST)
            if (now.hour, now.minute) < READY:                 # drop a half-finished bar
                close = close[close.index.date < now.date()]
                vol = vol.loc[close.index]
            have = int((close.reindex(columns=bs.TICKERS).count() >= 250).sum())
            if close[bs.BENCH].count() < 500 or have < len(bs.TICKERS) // 2:
                raise RuntimeError(f"incomplete download ({have} of {len(bs.TICKERS)} names)")
            for df, f in ((close, bs.PRICES), (vol, bs.VOLS)):
                df.to_csv(f + ".tmp")
                os.replace(f + ".tmp", f)                      # whole file or nothing
            w.CACHE.clear()
            return
        except Exception as e:
            err = e
            time.sleep(5 * (attempt + 1))
    raise RuntimeError(f"price download failed: {type(err).__name__}: {err}")


# ------------------------------------------------------------------ the rule
RULE_TEXT = "Buy Strong Buy + Neutral | sell below EMA5 | trail 3x volatility after +5% | initial stop 6%"


def compute():
    w.CACHE.clear()
    c, F = w.parse(RULES), w.features(bs.TICKERS)
    r = w.simulate(F, c, detail=True)
    ent, ex, buy, acc = w.masks(F, c)
    names, days, W = F["tickers"], F["days"], r["W"]
    p_all = F["p"]
    p, init = F["p"][-1], float(RULES["init_stop"])
    vix = float(F["vix"][-1, 0])
    rank = np.nan_to_num(F["mc"][-1], nan=-1e9)
    signal = lambda k: "Strong Buy" if buy[-1, k] else "Accumulating" if acc[-1, k] else "Neutral"
    fill, lv = r["fill"], r["levels"]
    cost = float(RULES["cost"]) / 100
    nxt = days[-1] + pd.offsets.BDay(1)                          # the next session (exchange holidays are not known here)
    nxt_s = f"{nxt:%Y-%m-%d}"
    dstr = lambda i: f"{days[i]:%Y-%m-%d}"
    # every trade the rule made: the order is decided at a close and fills at the next close
    closed, active = [], []
    for k, t in enumerate(names):
        on = fill[:, k] > 1e-9
        i = 0
        while i < len(on):
            if not on[i]:
                i += 1
                continue
            j = i
            while j + 1 < len(on) and on[j + 1]:
                j += 1
            end = j + 1 if j + 1 < len(on) else None
            a0 = float(p_all[i, k])
            if end is not None:
                b0 = float(p_all[end, k])
                why = "stop hit" if r["stopped"][end - 1, k] else "close below EMA5"
                closed.append(dict(symbol=t.replace(".NS", ""), entry_date=dstr(i), entry_price=round(a0, 2), exit_date=dstr(end), exit_price=round(b0, 2),
                                   days_held=int(end - i), return_pct=round((b0 / a0 - 1 - 2 * cost) * 100, 2), exit_reason=why))
            else:
                active.append((k, i, a0, W[-1, k] <= 0))        # last flag: exit already signalled today
            i = j + 1
    avg_days = float(np.mean([x["days_held"] for x in closed])) if closed else None
    typical = (days[-1] + pd.offsets.BDay(1 + int(round(avg_days)))).strftime("%Y-%m-%d") if avg_days else None
    OPEN_EXIT = "open"
    ema5 = lambda k: "close below EMA5 (%.2f) while price is more than 1%% above EMA20" % F["e5"][-1, k]
    base = lambda k: dict(symbol=names[k].replace(".NS", ""), name=NAMES.get(names[k], ""), signal=signal(k), price=round(float(p[k]), 2),
                          momentum=round(float(F["mc"][-1, k]), 2), stop_pct=init, exit_rule=ema5(k), trail_rule="after +5%: trail 3x daily volatility",
                          size_pct_of_capital=round(100.0 / RULES["slots"], 1))
    picks = []
    for k in range(len(names)):                                  # today's new buys: signalled at the last close, fill at the next close
        if W[-1, k] > 0 and fill[-1, k] <= 1e-9:
            picks.append(dict(base(k), status="NEW", entry_date=nxt_s, entry_price=None, exit_date=OPEN_EXIT, typical_exit_date=typical, pnl_pct=None,
                              stop=round(float(p[k]) * (1 - init / 100), 2)))
    for k, i0, a0, selling in active:                            # open trades stay as they were recommended, with the exit still open
        lvl = float(lv[-1, k])
        picks.append(dict(base(k), status="EXIT TODAY" if selling else "OPEN", entry_date=dstr(i0), entry_price=round(a0, 2),
                          exit_date=(nxt_s + " (sell at the next close)") if selling else OPEN_EXIT, typical_exit_date=None,
                          pnl_pct=round((float(p[k]) / a0 - 1) * 100, 2), stop=round(lvl, 2) if lvl else round(a0 * (1 - init / 100), 2)))
    taken = {x["symbol"] for x in picks}
    for k in np.argsort(-rank, kind="stable"):                   # free spots: next names that pass the buy rule
        if len(picks) >= RULES["slots"]:
            break
        if F["live"][-1, k] and ent[-1, k] and names[k].replace(".NS", "") not in taken:
            picks.append(dict(base(k), status="WAITING", entry_date=nxt_s, entry_price=None, exit_date=OPEN_EXIT, typical_exit_date=typical, pnl_pct=None,
                              stop=round(float(p[k]) * (1 - init / 100), 2)))
    picks.sort(key=lambda d: ["NEW", "OPEN", "EXIT TODAY", "WAITING"].index(d["status"]))
    closed.sort(key=lambda d: d["exit_date"], reverse=True)
    rt = [x["return_pct"] for x in closed]
    wins, losses = [x for x in rt if x > 0], [x for x in rt if x <= 0]
    model = dict(target_pct=round(float(np.median(wins)), 2) if wins else None, avg_return_pct=round(float(np.mean(rt)), 2) if rt else None,
                 win_rate_pct=round(100 * len(wins) / len(rt), 1) if rt else None, avg_loss_pct=round(float(np.mean(losses)), 2) if losses else None, trades=len(rt))
    stats = dict(trades=len(rt), win_rate_pct=round(100 * sum(x > 0 for x in rt) / len(rt), 1) if rt else None, avg_return_pct=round(float(np.mean(rt)), 2) if rt else None,
                 avg_days_held=round(avg_days, 1) if avg_days else None, best_pct=max(rt) if rt else None, worst_pct=min(rt) if rt else None, years=round(len(days) / 252, 1))
    d = np.asarray(r["daily"])
    full, year = w.stats(d), w.stats(d[-252:])
    eq = np.cumprod(1 + d)
    dd = (eq / np.maximum.accumulate(eq) - 1) * 100
    step = max(1, len(days) // 400)
    idx = list(range(0, len(days), step)) + ([len(days) - 1] if (len(days) - 1) % step else [])
    curve = dict(dates=[f"{days[i]:%Y-%m-%d}" for i in idx], rule=np.round(eq[idx] * 100, 1).tolist(),
                 nifty500=np.round(np.cumprod(1 + F["bench"])[idx] * 100, 1).tolist(), drawdown=np.round(dd[idx], 1).tolist())
    return dict(
        data_date=f"{days[-1]:%Y-%m-%d}", generated_at=datetime.now(IST).isoformat(timespec="seconds"), vix=round(vix, 2), rule=RULE_TEXT,
        top3=picks, model=model, recent_trades=closed, trade_stats=stats, curve=curve,
        backtest=dict(full=full, last_year=year, years=stats["years"]), slots=RULES["slots"],
        note="Entry and exit dates come from the rule's backtest: an order is decided at a close and fills at the next close. Past results do not predict the future. Not financial advice.")


def refresh(force=False):
    if not LOCK.acquire(blocking=False):
        return
    try:
        ST.update(running=True, error=None, last_try=time.time(), step="Downloading prices")
        have = local_last()
        if force or have is None or have < expected_session():
            try:
                download()
            except Exception as e:
                if have is None:
                    raise
                ST["error"] = str(e)                            # keep serving the last good data
        ST["step"] = "Calculating signals"
        if force or ST["result"] is None or ST["result"]["data_date"] != str(local_last()):
            ST["result"] = compute()
    except Exception as e:
        traceback.print_exc()
        ST["error"] = f"{type(e).__name__}: {e}"
    finally:
        ST.update(running=False, step="")
        LOCK.release()


def kick():
    """Start a background refresh if the data is older than the last finished session. Cheap; call on every request."""
    if ST["running"] or time.time() - ST["last_try"] < (60 if ST["result"] is None else RETRY_MIN * 60):
        return
    have = local_last()
    if ST["result"] is None or have is None or have < expected_session():
        threading.Thread(target=refresh, daemon=True).start()


def start():
    if ST["started"]:
        return
    ST["started"] = True

    def loop():
        while True:
            try:
                kick()
            except Exception:
                traceback.print_exc()
            time.sleep(600)
    threading.Thread(target=loop, daemon=True).start()


def snapshot():
    r = ST["result"]
    stale = bool(r) and r["data_date"] < str(expected_session())
    return r, dict(stale=stale, refreshing=ST["running"], step=ST["step"], refresh_error=ST["error"], expected_session=str(expected_session()))


# ------------------------------------------------------------------ web
@app.before_request
def wake():
    if request.path in ("/", "/api/top3", "/api/top3.csv", "/api/history"):
        kick()


@app.after_request
def cors(resp):
    if request.path.startswith("/api/"):
        resp.headers["Access-Control-Allow-Origin"] = "*"
        resp.headers["Cache-Control"] = "no-store"
    return resp


@app.get("/")
def home():
    return send_file(os.path.join(APP_DIR, "index.html"))


@app.get("/healthz")
def healthz():
    return "ok"


def warming(st):
    return jsonify(status="warming_up", detail=st["step"] or "Downloading prices and calculating; try again in a minute or two.", error=st["refresh_error"]), 202


TICK = {"OIL.NS": 0.05}                                          # every other name here is an ETF with a 0.01 tick


def tick(sym, v, mode="nearest"):
    t = TICK.get(sym + ".NS", 0.01)
    n = v / t
    n = np.ceil(n - 1e-9) if mode == "up" else np.floor(n + 1e-9) if mode == "down" else round(n)
    return round(float(n * t), 2)


def with_gtt(x, m, capital):
    """Add entry / exit / expected-return fields and ready-to-send Zerodha Kite GTT payloads to one recommendation."""
    sym, status = x["symbol"], x["status"]
    entry = x["entry_price"] or x["price"]                      # open trade: the price it was recommended at; otherwise the last close
    last = x["price"]
    stop = x["stop"]
    tgt_pct = m["target_pct"] if m["target_pct"] else None
    target = tick(sym, max(entry * (1 + tgt_pct / 100), last * 1.01), "up") if tgt_pct else None
    qty = int((capital * x["size_pct_of_capital"] / 100) // entry) if capital and entry else 0
    risk = (entry - stop) / entry * 100
    out = dict(x, entry_price=round(entry, 2), exit_price=target, stop_loss_price=stop, target_return_pct=round((target / entry - 1) * 100, 2) if target else None,
               risk_pct=round(risk, 2), reward_risk=round(((target / entry - 1) * 100) / risk, 2) if target and risk > 0 else None,
               expected_return_pct=m["avg_return_pct"], historical_win_rate_pct=m["win_rate_pct"], quantity=qty, capital_used=round(qty * entry),
               expected_profit=round(qty * entry * m["avg_return_pct"] / 100) if m["avg_return_pct"] is not None else None, max_loss=round(qty * (entry - stop)))
    cond = lambda vals: dict(exchange="NSE", tradingsymbol=sym, trigger_values=vals, last_price=round(last, 2))
    leg = lambda side, price: dict(exchange="NSE", tradingsymbol=sym, transaction_type=side, quantity=qty, order_type="LIMIT", product="CNC", price=price)
    gtt = {}
    if status in ("NEW", "WAITING"):                            # single-leg buy GTT, just above the last close so it has a direction
        trig = tick(sym, last * 1.002, "up")
        gtt["buy"] = dict(type="single", condition=cond([trig]), orders=[leg("BUY", tick(sym, trig * 1.005, "up"))])
    if status != "EXIT TODAY" and target and qty:               # two-leg (OCO) sell GTT: stop-loss leg first, then target leg
        sl_limit, tg_limit = tick(sym, stop * 0.99, "down"), tick(sym, target * 0.998, "down")
        gtt["sell_oco"] = dict(type="two-leg", condition=cond([stop, target]), orders=[leg("SELL", sl_limit), leg("SELL", tg_limit)],
                               place="after the buy has filled" if status != "OPEN" else "now")
    if status == "EXIT TODAY":
        gtt["note"] = "The rule has signalled an exit: sell at the next close. Cancel the open sell GTT."
    out["gtt"] = gtt
    return out


@app.get("/api/top3")
@app.get("/api/top3.csv")
def top3():
    """The recommendations and the log of past trades. Open trades stay listed as recommended, with exit_date "open"."""
    r, st = snapshot()
    if not r:
        return warming(st)
    try:
        cap = max(0.0, float(request.args.get("capital", 100000)))
    except ValueError:
        cap = 100000.0
    if request.args.get("format") == "csv" or request.path.endswith(".csv"):
        cols = ["symbol", "status", "entry_date", "entry_price", "exit_price", "stop_loss_price", "expected_return_pct", "target_return_pct", "risk_pct", "quantity", "exit_date", "signal"]
        recs = [with_gtt(x, r["model"], cap) for x in r["top3"]]
        lines = [",".join(cols + ["data_date", "stale"])] + [",".join('"%s"' % ("" if x.get(c) is None else x.get(c)) for c in cols) + f',{r["data_date"]},{st["stale"]}' for x in recs]
        return Response("\n".join(lines) + "\n", mimetype="text/csv")
    try:
        lim = max(0, min(int(request.args.get("limit", 50)), 1000))
    except ValueError:
        lim = 50
    return jsonify(dict(data_date=r["data_date"], generated_at=r["generated_at"], vix=r["vix"], rule=r["rule"], capital=cap, recommendations=[with_gtt(x, r["model"], cap) for x in r["top3"]],
                        model=dict(r["model"], meaning="target_pct is the median gain of winning trades; avg_return_pct is the average result of every trade after costs (the expected return)"),
                        past_trades=r["recent_trades"][:lim], note=r["note"], **st))


@app.get("/api/history")
def history():
    """Chart data and trade statistics for the web page."""
    r, st = snapshot()
    if not r:
        return warming(st)
    return jsonify(dict(data_date=r["data_date"], vix=r["vix"], trade_stats=r["trade_stats"], backtest=r["backtest"], curve=r["curve"]))


@app.post("/api/refresh")
def force_refresh():
    threading.Thread(target=refresh, kwargs=dict(force=True), daemon=True).start()
    return jsonify(ok=True)


start()                                                 # also runs under gunicorn, because it happens at import

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 8300))
    app.run(host="0.0.0.0" if os.environ.get("PORT") else "127.0.0.1", port=port)
