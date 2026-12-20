"""Alpha Aggressor, simple edition: one fixed rule, a web page and a JSON API, always on the latest prices.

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
def compute():
    w.CACHE.clear()
    c, F = w.parse(RULES), w.features(bs.TICKERS)
    r = w.simulate(F, c, detail=True)
    ent, ex, buy, acc = w.masks(F, c)
    names, days, W = F["tickers"], F["days"], r["W"]
    p, init = F["p"][-1], float(RULES["init_stop"])
    vix = float(F["vix"][-1, 0])
    rank = np.nan_to_num(F["mc"][-1], nan=-1e9)
    signal = lambda k: "Strong Buy" if buy[-1, k] else "Accumulating" if acc[-1, k] else "Neutral"
    model = {}
    for k, t in enumerate(names):
        now, before = W[-1, k] > 0, W[-2, k] > 0
        if now or before:
            model[t] = "BUY" if now and not before else "HOLD" if now else "SELL"

    def row(k):
        t = names[k]
        return dict(ticker=t, symbol=t.replace(".NS", ""), name=NAMES.get(t, ""), signal=signal(k), price=round(float(p[k]), 2),
                    momentum=round(float(F["mc"][-1, k]), 2), vs_ema20_pct=round(float((p[k] / F["e20"][-1, k] - 1) * 100), 2))

    picks = []
    for k in np.argsort(-rank, kind="stable"):
        t = names[k]
        if not F["live"][-1, k] or not ent[-1, k] or model.get(t) in ("HOLD", "SELL"):
            continue
        d = row(k)
        d.update(action="BUY", model_buys_today=model.get(t) == "BUY", stop=round(float(p[k]) * (1 - init / 100), 2), stop_pct=init,
                 exit_rule="close below EMA5 (%.2f)" % F["e5"][-1, k], trail_rule="after +5%: trail 3x daily volatility",
                 size_pct_of_capital=round(100.0 / RULES["slots"], 1))
        picks.append(d)
    picks.sort(key=lambda d: not d["model_buys_today"])         # names the portfolio really buys today come first
    holdings = []
    for k, t in enumerate(names):
        if model.get(t) in ("HOLD", "SELL"):
            d = row(k)
            lvl = float(r["levels"][-1, k])
            d.update(action=model[t], stop=round(lvl, 2) if lvl else None, ema5=round(float(F["e5"][-1, k]), 2))
            holdings.append(d)
    holdings += [dict(row(names.index(t)), action="BUY", stop=round(float(p[names.index(t)]) * (1 - init / 100), 2)) for t in model if model[t] == "BUY"]
    holdings.sort(key=lambda d: ["SELL", "BUY", "HOLD"].index(d["action"]))
    watch = [dict(row(k), can_buy=bool(ent[-1, k]), sell_rule_on=bool(ex[-1, k])) for k in np.argsort(-rank, kind="stable") if F["live"][-1, k]]
    full, year = w.stats(r["daily"]), w.stats(r["daily"][-252:])
    bench = F["bench"]
    step = max(1, len(days) // 300)
    return dict(
        data_date=f"{days[-1]:%Y-%m-%d}", generated_at=datetime.now(IST).isoformat(timespec="seconds"),
        vix=round(vix, 2), rule="Buy Strong Buy + Neutral | sell below EMA5 | trail 3x volatility after +5% | initial stop 6% | 3 holdings",
        top3=picks[:3], holdings=holdings, watchlist=watch,
        slots=RULES["slots"], free_slots=max(0, RULES["slots"] - sum(1 for v in model.values() if v in ("HOLD",))),
        backtest=dict(full=full, last_year=year, years=round(len(days) / 252, 1)),
        curve=dict(dates=[f"{d:%Y-%m-%d}" for d in days[::step]], rule=np.round(np.cumprod(1 + r["daily"])[::step] * 100, 1).tolist(),
                   nifty500=np.round(np.cumprod(1 + bench)[::step] * 100, 1).tolist()),
        note="Past results do not predict the future. Not financial advice.")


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
    if request.path in ("/", "/api/signals", "/api/top3", "/api/top3.csv"):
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


@app.get("/api/signals")
def signals():
    r, st = snapshot()
    return jsonify(dict(r, **st)) if r else warming(st)


@app.get("/api/top3")
@app.get("/api/top3.csv")
def top3():
    r, st = snapshot()
    if not r:
        return warming(st)
    if request.args.get("format") == "csv" or request.path.endswith(".csv"):
        cols = ["symbol", "action", "price", "stop", "stop_pct", "signal", "momentum", "size_pct_of_capital", "model_buys_today"]
        lines = [",".join(cols + ["data_date", "stale"])] + [",".join('"%s"' % x.get(c, "") for c in cols) + f',{r["data_date"]},{st["stale"]}' for x in r["top3"]]
        return Response("\n".join(lines) + "\n", mimetype="text/csv")
    return jsonify(dict(data_date=r["data_date"], generated_at=r["generated_at"], vix=r["vix"], rule=r["rule"], recommendations=r["top3"],
                        sell_now=[h["symbol"] for h in r["holdings"] if h["action"] == "SELL"], note=r["note"], **st))


@app.post("/api/refresh")
def force_refresh():
    threading.Thread(target=refresh, kwargs=dict(force=True), daemon=True).start()
    return jsonify(ok=True)


start()                                                 # also runs under gunicorn, because it happens at import

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 8300))
    app.run(host="0.0.0.0" if os.environ.get("PORT") else "127.0.0.1", port=port)
