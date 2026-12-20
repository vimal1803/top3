"""Web UI: customise the Alpha Aggressor rules and search for the best entry + exit combination.

Put this file next to backtest_signals.py, then:
    pip install flask yfinance pandas numpy
    python backtest_web.py          -> open http://127.0.0.1:8090
"""
import itertools
import os
import threading

import numpy as np
import pandas as pd
from flask import Flask, Response, jsonify, request

import backtest_signals as bs

app = Flask(__name__)
CACHE = {}
JOB = {"running": False, "done": 0, "total": 0, "rows": [], "error": None}
LOCK = threading.Lock()


def data():
    if "d" not in CACHE:
        close, vol = bs.load("8y")
        close = close[close[bs.BENCH].notna()].copy()
        close[[bs.BENCH, bs.VIX]] = close[[bs.BENCH, bs.VIX]].ffill()
        CACHE["d"] = close
    return CACHE["d"]


def features(tickers):
    """Per-day, per-ticker inputs shared by every parameter set."""
    key = tuple(tickers)
    if key in CACHE:
        return CACHE[key]
    close = data()
    px = close.reindex(columns=tickers)
    F = {n: pd.DataFrame(np.nan, index=close.index, columns=tickers)
         for n in ("p", "mc", "wc", "ds", "dsp", "e20", "e3", "e5", "e8", "e10", "vol20")}
    for t in tickers:
        if px[t].count() < 40:
            continue
        p = px[t].loc[px[t].first_valid_index():].ffill()
        b = close[bs.BENCH].loc[p.index]
        ds = bs.curl(p, b, 3).ewm(span=3, adjust=False).mean()
        vals = dict(p=p, mc=bs.curl(p, b, 20), wc=bs.curl(p, b, 5), ds=ds, dsp=ds.shift(),
                    e20=p.ewm(span=20, adjust=False).mean())
        for n in (3, 5, 8, 10):
            vals[f"e{n}"] = p.ewm(span=n, adjust=False).mean()
        vals["vol20"] = p.pct_change().rolling(20).std()
        for n, s in vals.items():
            s = s.copy()
            s.iloc[:30] = np.nan  # warm-up
            F[n].loc[p.index, t] = s
    live = F["p"].notna().sum(axis=1)
    days = live.index[live >= min(8, len(tickers))]
    if len(days) < 120:
        raise ValueError("Not enough history: select more names or refresh the data.")
    days = close.index[close.index >= days[0]]
    out = {n: f.loc[days].to_numpy(float) for n, f in F.items()}
    out["live"] = ~np.isnan(out["p"])
    rets = px.ffill().pct_change(fill_method=None).loc[days].fillna(0)
    out["rets"] = rets.to_numpy()
    out["bench"] = close[bs.BENCH].pct_change(fill_method=None).loc[days].fillna(0).to_numpy()
    out["vix"] = close[bs.VIX].loc[days].to_numpy()[:, None]
    out["days"], out["tickers"] = days, list(tickers)
    CACHE[key] = out
    return out


def by_vix(F, c):
    """Daily value of every setting, chosen by that day's India VIX."""
    b = c.get("bands")
    if b is None:   # same adjustments as the original app
        cap, d, v = c["cap"], c["decay"] or 0.0, c["velocity"]
        b = dict(velocity=[v, v * 1.2, v * 1.8], buy_zone=[c["buy_zone"]] * 3,
                 cap=[cap, cap, 1 + (cap - 1) / 2], trail=[c["trail"] or 3] * 3, decay=[d, d, d + 0.05],
                 stop_dist=[c["stop_dist"]] * 3, init_stop=[c["init_stop"]] * 3, arm=[c["arm"]] * 3,
                 slots=[c["slots"]] * 3)
    vix = F["vix"][:, 0]
    r = (vix >= c.get("vix_lo", 14)).astype(int) + (vix >= c.get("vix_hi", 18))
    return {k: np.asarray(v, float)[r] for k, v in b.items()}


def masks(F, c):
    """Independent boolean conditions for one parameter set."""
    p, e20, ds = F["p"], F["e20"], F["ds"]
    s = {k: v[:, None] for k, v in by_vix(F, c).items()}
    with np.errstate(invalid="ignore", divide="ignore"):
        dist = p / e20
        trend = (F["wc"] > 0) | (F["mc"] > 0)
        ex = np.zeros(p.shape, bool)
        if c["cap"]:
            ex |= dist >= s["cap"]
        if c["trail"]:
            line = np.select([s["trail"] <= 3, s["trail"] <= 5, s["trail"] <= 8], [F["e3"], F["e5"], F["e8"]], F["e10"])
            ex |= (p < line) & (dist > 1.01)
        if c["decay"] is not None:
            ex |= (ds < s["decay"]) & (dist > 1.02)
        buy = (ds > s["velocity"]) & (ds > F["dsp"]) & trend & (p <= e20 * s["buy_zone"])
        acc = (ds > 0) & trend & ~buy
        neu = F["live"] & ~buy & ~acc
    if c["neutral_exit"]:
        ex |= neu
    ent = np.zeros(p.shape, bool)
    for name, m in (("buy", buy), ("acc", acc), ("neu", neu)):
        if name in c["entry"]:
            ent |= m
    # optional overlays from study.py: extra early exits, extra early entries, and a re-buy block after an early exit
    if c.get("ex_extra") is not None:
        ex = ex | c["ex_extra"]
    if c.get("ent_extra") is not None:
        ent = ent | c["ent_extra"]
    if c.get("ent_block") is not None:
        ent = ent & ~c["ent_block"]
    return ent & ~ex & F["live"], ex, buy, acc


def review_days(days, freq):
    """True on the last session of each week / month (every session if daily)."""
    if freq == "D":
        return np.ones(len(days), bool)
    per = days.to_period(freq)
    nxt = days[1:].append(pd.DatetimeIndex([days[-1] + pd.offsets.BDay(1)])).to_period(freq)
    return np.asarray(per != nxt)


def simulate(F, c, detail=False):
    ent, ex, buy, acc = masks(F, c)
    p, rank = F["p"], np.nan_to_num(F["mc"], nan=-1e9)
    order = np.argsort(-rank, axis=1, kind="stable")
    n_days, n = p.shape
    s = by_vix(F, c)
    slots = np.minimum(s["slots"], n).astype(int)
    size = max(int(slots.max()), 1)                     # each holding is 1/size; fewer slots means more cash
    mode, arm, init = c["stop_mode"], s["arm"] / 100, s["init_stop"] / 100
    # trailing distance per day: fixed %, or a multiple of the name's own 20-day daily volatility
    if mode == "pct":
        dist = np.broadcast_to(s["stop_dist"][:, None] / 100, p.shape)
    elif mode == "vol":
        dist = np.clip(s["stop_dist"][:, None] * np.nan_to_num(F["vol20"], nan=0.05), 0.02, 0.5)
    else:
        dist = None
    W = np.zeros((n_days, n))
    stopped = np.zeros((n_days, n), bool)
    held = np.zeros(n, bool)
    age, cool = np.zeros(n, int), np.zeros(n, int)
    entry, peak, level = np.zeros(n), np.zeros(n), np.zeros(n)
    levels = np.zeros((n_days, n))
    review = review_days(F["days"][:n_days], c.get("rebalance", "D"))
    for i in range(n_days):
        cool = np.maximum(cool - 1, 0)
        age = np.where(held, age + 1, 0)
        new = age == 1                                  # the day the order actually fills
        entry = np.where(new, p[i], entry)
        peak = np.where(new, p[i], np.fmax(peak, p[i]))
        level = np.where(new, 0, level)
        if dist is not None:                            # ratchet: the stop only moves up
            armed = held & (peak >= entry * (1 + arm[i]))
            level = np.where(armed, np.fmax(level, peak * (1 - dist[i])), level)
        if init[i]:                                     # initial stop can tighten, never loosen
            level = np.where(held, np.fmax(level, entry * (1 - init[i])), level)
        stop_at = level
        hit = held & (age >= 1) & (p[i] <= stop_at)
        stopped[i] = hit
        cool = np.where(hit, c["cooldown"], cool)       # no immediate re-buy after a stop
        out = hit | (ex[i] & review[i])
        held &= ~out
        free = slots[i] - held.sum()
        if free > 0 and review[i]:
            ok = ent[i] & ~held & ~out & (cool == 0)
            cand = order[i][ok[order[i]]][:free]
            held[cand] = True
            age[cand] = 0
        W[i] = held / size
        levels[i] = np.where(held & (age >= 1), stop_at, 0)
    fill = np.vstack([np.zeros((1, n)), W[:-1]])          # trade at next close
    prev = np.vstack([np.zeros((1, n)), fill[:-1]])       # earns from the day after
    turn = np.abs(fill - prev).sum(axis=1)
    daily = (prev * F["rets"]).sum(axis=1) - turn * c["cost"] / 100
    res = dict(daily=daily, trades=int(((fill > 0) & (prev == 0)).sum()), invested=fill.sum(axis=1).mean() * 100)
    if detail:
        res.update(W=W, fill=fill, levels=levels, stopped=stopped)
    return res


def stats(d):
    d = pd.Series(d)
    s = bs.stats(d)
    s["calmar"] = s["cagr"] / abs(s["maxdd"]) if s["maxdd"] < 0 else 0.0
    return {k: round(float(v), 2) for k, v in s.items()}


BAND_LIMITS = dict(velocity=(0, 3), buy_zone=(0.9, 1.5), cap=(1.01, 1.5), trail=(3, 10), decay=(-2, 1),
                   stop_dist=(0.5, 50), init_stop=(0, 50), arm=(0, 50), slots=(0, len(bs.TICKERS)))


def parse(j):
    num = lambda k, d, lo, hi: min(max(float(j.get(k, d)), lo), hi)
    out = dict(
        entry=[e for e in j.get("entry", ["buy"]) if e in ("buy", "acc", "neu")],
        cap=num("cap", 1.06, 1.01, 1.5) if j.get("use_cap") else 0,
        trail=int(j.get("trail", 3)) if j.get("use_trail") and int(j.get("trail", 3)) in (3, 5, 8, 10) else 0,
        decay=num("decay", -0.05, -2, 1) if j.get("use_decay") else None,
        neutral_exit=bool(j.get("neutral_exit")),
        stop_mode=j.get("stop_mode") if j.get("stop_mode") in ("pct", "vol") else "off",
        stop_dist=num("stop_dist", 8, 0.5, 50),
        arm=num("arm", 0, 0, 50),
        init_stop=num("init_stop", 0, 0, 50),
        cooldown=int(num("cooldown", 5, 0, 60)),
        velocity=num("velocity", 0.4, 0, 3),
        buy_zone=num("buy_zone", 1.05, 0.9, 1.5),
        slots=int(num("slots", 5, 1, len(bs.TICKERS))),
        cost=num("cost", 0.15, 0, 2),
        train=num("train", 0.6, 0.3, 0.9),
        rebalance=j.get("rebalance") if j.get("rebalance") in ("W", "M") else "D",
    )
    if "bands" in j:   # one value per VIX range: [calm, moderate, high]
        out["vix_lo"] = num("vix_lo", 14, 5, 80)
        out["vix_hi"] = max(num("vix_hi", 18, 5, 80), out["vix_lo"])
        bands = {k: [min(max(float(v), lo), hi) for v in j["bands"][k]] for k, (lo, hi) in BAND_LIMITS.items()}
        if not j.get("vix_on", True):
            bands = {k: [v[0]] * 3 for k, v in bands.items()}
        out["bands"] = bands
    return out


def tickers_of(j):
    t = [x for x in j.get("tickers", bs.TICKERS) if x in bs.TICKERS]
    if not t:
        raise ValueError("Select at least one name.")
    return t


@app.errorhandler(Exception)
def failed(e):
    return jsonify(error=f"{type(e).__name__}: {e}"), 400


@app.post("/api/run")
def run():
    j = request.get_json()
    c, F = parse(j), features(tickers_of(j))
    r = simulate(F, c, detail=True)
    days, d, names = F["days"], r["daily"], F["tickers"]
    cut = int(len(days) * c["train"])
    live = F["live"]
    ew = (F["rets"] * live).sum(1) / np.maximum(live.sum(1), 1)
    curve = lambda x: np.round(np.cumprod(1 + x) * 100, 2).tolist()

    trades = []
    for k, t in enumerate(names):
        start = None
        for i, on in enumerate(r["fill"][:, k] > 0):
            if on and start is None:
                start = i
            if start is not None and (not on or i == len(days) - 1):
                a, b = F["p"][start, k], F["p"][i, k]
                why = "" if on else ("stop" if r["stopped"][i - 1, k] else "signal")
                trades.append(dict(why=why, ticker=t, entry=f"{days[start]:%Y-%m-%d}", exit="open" if on else f"{days[i]:%Y-%m-%d}",
                                   ret=round(float((b / a - 1) * 100 - (1 if on else 2) * c["cost"]), 2)))
                start = None
    trades.sort(key=lambda x: x["entry"], reverse=True)
    wins = [t["ret"] > 0 for t in trades if t["exit"] != "open"]

    W = r["W"]
    before = W[-2] > 0
    today = []
    for k, t in enumerate(names):
        now = W[-1, k] > 0
        action = "BUY" if now and not before[k] else "HOLD" if now else "SELL" if before[k] else None
        if action:
            today.append(dict(ticker=t, action=action, price=round(float(F["p"][-1, k]), 2),
                              stop=round(float(r["levels"][-1, k]), 2) or "-"))

    return jsonify(
        dates=[f"{x:%Y-%m-%d}" for x in days], cut=cut,
        curves={"Strategy": curve(d), "Nifty 500": curve(F["bench"]), "Equal weight": curve(ew)},
        stats={n: {p: stats(x[s]) for p, s in (("train", slice(0, cut)), ("test", slice(cut, None)), ("full", slice(None)))}
               for n, x in (("Strategy", d), ("Nifty 500", F["bench"]), ("Equal weight", ew))},
        n_trades=r["trades"], invested=round(float(r["invested"]), 1),
        win_rate=round(100 * float(np.mean(wins)), 1) if wins else None,
        trades=trades[:200], today=today)


def search(F, base, objective):
    try:
        entries = [list(e) for r in (1, 2, 3) for e in itertools.combinations(("buy", "acc", "neu"), r)]
        stops = [("off", 8, 0, 0), ("pct", 8, 0, 0), ("pct", 8, 5, 6), ("pct", 12, 5, 8),
                 ("vol", 3, 0, 0), ("vol", 3, 5, 6), ("vol", 4, 5, 8)]   # mode, distance, arm %, initial %
        grid = list(itertools.product(
            entries, (0, 1.06, 1.10), (0, 5, 10), (None, -0.05), (False, True), stops, (3, 5, len(F["tickers"]))))
        grid = [g for g in grid if not (g[4] and "neu" in g[0])]
        JOB["total"] = len(grid)
        cut = int(len(F["days"]) * base["train"])
        rows = []
        for i, (entry, cap, trail, decay, neu, (mode, sd, arm, init), slots) in enumerate(grid):
            c = dict(base, entry=entry, cap=cap, trail=trail, decay=decay, neutral_exit=neu, stop_mode=mode, stop_dist=sd, arm=arm, init_stop=init, slots=slots)
            r = simulate(F, c)
            tr, te = stats(r["daily"][:cut]), stats(r["daily"][cut:])
            rows.append(dict(cfg=c, score=tr[objective], train=tr, test=te, trades=r["trades"]))
            JOB["done"] = i + 1
        rows.sort(key=lambda x: x["score"], reverse=True)
        JOB["rows"], JOB["all"] = rows[:25], rows
    except Exception as e:
        JOB["error"] = f"{type(e).__name__}: {e}"
    finally:
        JOB["running"] = False


@app.post("/api/optimise")
def optimise():
    j = request.get_json()
    F, base = features(tickers_of(j)), parse(j)
    obj = j.get("objective") if j.get("objective") in ("cagr", "sharpe", "calmar") else "cagr"
    with LOCK:
        if JOB["running"]:
            return jsonify(error="A search is already running."), 409
        JOB.update(running=True, done=0, total=0, rows=[], all=[], error=None)
    threading.Thread(target=search, args=(F, base, obj), daemon=True).start()
    return jsonify(ok=True)


@app.get("/api/progress")
def progress():
    return jsonify({k: v for k, v in JOB.items() if k != "all"})


@app.get("/api/results.csv")
def results_csv():
    flat = [{**{k: (" + ".join(v) if k == "entry" else v) for k, v in r["cfg"].items()},
             **{f"train_{k}": v for k, v in r["train"].items()},
             **{f"test_{k}": v for k, v in r["test"].items()}, "trades": r["trades"]} for r in JOB.get("all", [])]
    return Response(pd.DataFrame(flat).to_csv(index=False), mimetype="text/csv",
                    headers={"Content-Disposition": "attachment; filename=backtest_results.csv"})


@app.post("/api/refresh")
def refresh():
    if JOB["running"]:
        return jsonify(error="Wait for the search to finish."), 409
    for f in (bs.PRICES, bs.VOLS):
        if os.path.exists(f):
            os.replace(f, f + ".bak")
    CACHE.clear()
    try:
        d = data()
        if d[bs.TICKERS].count().sum() == 0:
            raise ValueError("download returned no prices")
    except Exception:
        for f in (bs.PRICES, bs.VOLS):
            if os.path.exists(f + ".bak"):
                os.replace(f + ".bak", f)
        CACHE.clear()
        raise
    return jsonify(last=f"{d.index[-1]:%Y-%m-%d}")


PAGE = """<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>Alpha backtest lab</title>
<style>
*{box-sizing:border-box}body{margin:0;font:13px system-ui,sans-serif;color:#1a1d2e;background:#f6f7f9}
header{padding:14px 20px;background:#212529;color:#fff;font-size:18px;font-weight:700}
main{display:grid;grid-template-columns:290px minmax(0,1fr);gap:16px;padding:16px}
@media(max-width:800px){main{grid-template-columns:1fr}}
section{background:#fff;border:1px solid #dee2e6;border-radius:10px;padding:14px;margin-bottom:14px;overflow-x:auto}
h3{margin:0 0 8px;font-size:12px;text-transform:uppercase;color:#6c757d}
label{display:flex;justify-content:space-between;align-items:center;gap:8px;margin:5px 0}
input[type=number],select{width:90px}
button{width:100%;padding:9px;margin-top:6px;border:0;border-radius:6px;background:#dc3545;color:#fff;font-weight:700;cursor:pointer}
button.alt{background:#495057}td button{width:auto;padding:4px 10px;margin:0}
table{width:100%;border-collapse:collapse}th,td{padding:6px 8px;border-bottom:1px solid #eee;text-align:right;white-space:nowrap}
th:first-child,td:first-child{text-align:left}.up{color:#198754}.down{color:#dc3545}
#msg{padding:8px 0;color:#842029}svg{width:100%;height:280px}progress{width:100%}
</style>
<header>Alpha Aggressor: backtest lab</header>
<main><div>
<section><h3>Buy when signal is</h3>
<label>Strong Buy<input type="checkbox" class="entry" value="buy" checked></label>
<label>Accumulating<input type="checkbox" class="entry" value="acc" checked></label>
<label>Neutral<input type="checkbox" class="entry" value="neu"></label>
<label>Momentum needed<input type="number" id="velocity" value="0.4" step="0.05"></label>
<label>Max price / EMA20<input type="number" id="buy_zone" value="1.05" step="0.01"></label></section>
<section><h3>Sell when</h3>
<label><span><input type="checkbox" id="use_cap" checked> Parabolic: price / EMA20</span><input type="number" id="cap" value="1.06" step="0.01"></label>
<label><span><input type="checkbox" id="use_trail" checked> Short-term break: below EMA</span><select id="trail"><option>3</option><option>5</option><option>8</option><option>10</option></select></label>
<label><span><input type="checkbox" id="use_decay" checked> Decay: momentum under</span><input type="number" id="decay" value="-0.05" step="0.01"></label>
<label><span><input type="checkbox" id="neutral_exit"> Signal turns Neutral</span></label>
<label>Trailing stop<select id="stop_mode"><option value="vol">Volatility</option><option value="pct">Percent</option><option value="off">Off</option></select></label>
<label>Distance (x volatility, or %)<input type="number" id="stop_dist" value="3" step="0.5"></label>
<label>Start trailing after gain %<input type="number" id="arm" value="5" step="1"></label>
<label>Initial stop below entry % (0 = off)<input type="number" id="init_stop" value="6" step="1"></label>
<label>Days before re-buy after stop<input type="number" id="cooldown" value="5" step="1"></label></section>
<section><h3>Portfolio and test</h3>
<label>Max holdings<input type="number" id="slots" value="5" step="1"></label>
<label>Cost per side %<input type="number" id="cost" value="0.15" step="0.05"></label>
<label>Train share<input type="number" id="train" value="0.6" step="0.05"></label>
<details><summary>Names</summary><div id="names"></div></details>
<button onclick="runNow()">Run backtest</button>
<label>Optimise for<select id="objective"><option value="cagr">Return</option><option value="sharpe">Sharpe</option><option value="calmar">Return / drawdown</option></select></label>
<button onclick="optimise()">Find best buy + sell combination</button>
<button class="alt" onclick="refresh()">Download fresh prices</button></section>
</div><div>
<div id="msg"></div>
<section id="opt" hidden><h3>Best combinations (ranked on train, check test)</h3><progress id="bar" max="1" value="0"></progress><div id="best"></div></section>
<section><h3>Performance</h3><div id="summary">Set your rules, then run.</div><div id="chart"></div></section>
<section><h3>Latest day under this rule</h3><div id="today"></div></section>
<section><h3>Recent trades</h3><div id="trades"></div></section>
</div></main>
<script>
const $=id=>document.getElementById(id), TICKERS=__TICKERS__;
$('names').innerHTML=TICKERS.map(t=>`<label>${t}<input type="checkbox" class="tk" value="${t}" checked></label>`).join('');
const nums=['velocity','buy_zone','cap','trail','decay','stop_mode','stop_dist','arm','init_stop','cooldown','slots','cost','train','objective'], flags=['use_cap','use_trail','use_decay','neutral_exit'];
const form=()=>{const j={};nums.forEach(k=>j[k]=$(k).value);flags.forEach(k=>j[k]=$(k).checked);
 j.entry=[...document.querySelectorAll('.entry:checked')].map(e=>e.value);j.tickers=[...document.querySelectorAll('.tk:checked')].map(e=>e.value);return j};
async function api(url,body){const r=await fetch(url,body===undefined?{}:{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(body)});
 const j=await r.json();if(!r.ok)throw new Error(j.error);return j}
const fail=e=>$('msg').textContent=e.message;
const table=(head,rows)=>`<table><tr>${head.map(h=>`<th>${h}</th>`).join('')}</tr>${rows.map(r=>`<tr>${r.map(c=>`<td>${c}</td>`).join('')}</tr>`).join('')}</table>`;
const pct=v=>`<span class="${v<0?'down':'up'}">${v}%</span>`;
async function runNow(){$('msg').textContent='';$('summary').textContent='Running...';try{show(await api('/api/run',form()))}catch(e){fail(e);$('summary').textContent=''}}
function show(r){
 const rows=Object.entries(r.stats).map(([n,s])=>[n,pct(s.train.cagr),pct(s.train.maxdd),pct(s.test.cagr),pct(s.test.maxdd),s.test.sharpe]);
 $('summary').innerHTML=table(['','Train CAGR','Train drawdown','Test CAGR','Test drawdown','Test Sharpe'],rows)+
  `<p>${r.n_trades} trades, win rate ${r.win_rate??'-'}%, average ${r.invested}% invested</p>`;
 const colors=['#dc3545','#6c757d','#0d6efd'], all=Object.values(r.curves).flat(), lo=Math.min(...all), hi=Math.max(...all), n=r.dates.length;
 const x=i=>40+i/(n-1)*950, y=v=>260-(v-lo)/(hi-lo||1)*245;
 $('chart').innerHTML=`<svg viewBox="0 0 1000 280" preserveAspectRatio="none">
  <line x1="${x(r.cut)}" x2="${x(r.cut)}" y1="10" y2="260" stroke="#adb5bd" stroke-dasharray="5"/>
  <text x="${x(r.cut)+5}" y="20" font-size="12">test starts</text><text x="0" y="20" font-size="12">${hi.toFixed(0)}</text><text x="0" y="260" font-size="12">${lo.toFixed(0)}</text>
  <text x="40" y="276" font-size="12">${r.dates[0]}</text><text x="915" y="276" font-size="12">${r.dates[n-1]}</text>
  ${Object.values(r.curves).map((c,k)=>`<polyline fill="none" stroke="${colors[k]}" stroke-width="1.6" points="${c.map((v,i)=>x(i)+','+y(v)).join(' ')}"/>`).join('')}</svg>
  <div>${Object.keys(r.curves).map((k,i)=>`<b style="color:${colors[i]}">&#9632; ${k}</b>`).join(' &nbsp; ')} (start = 100)</div>`;
 $('today').innerHTML=r.today.length?`<p>As of ${r.dates[n-1]}</p>`+table(['Name','Action','Close','Sell if close is at or below'],r.today.map(t=>[t.ticker,t.action,t.price,t.stop])):'All cash.';
 $('trades').innerHTML=table(['Name','Entry','Exit','Sold by','Return'],r.trades.map(t=>[t.ticker,t.entry,t.exit,t.why,pct(t.ret)]));
}
const sells=c=>[c.cap&&`cap ${c.cap}`,c.trail&&`below EMA${c.trail}`,c.decay!==null&&`decay ${c.decay}`,c.neutral_exit&&'neutral',c.stop_mode!=='off'&&`trail ${c.stop_dist}${c.stop_mode==='pct'?'%':'x vol'} after +${c.arm}%`,c.init_stop&&`initial ${c.init_stop}%`].filter(Boolean).join(', ')||'never';
let BEST=[];
async function optimise(){$('msg').textContent='';try{await api('/api/optimise',form());$('opt').hidden=false;$('best').innerHTML='';poll()}catch(e){fail(e)}}
async function poll(){try{const j=await api('/api/progress');$('bar').max=j.total||1;$('bar').value=j.done;
 if(j.running)return setTimeout(poll,1000);if(j.error)throw new Error(j.error);BEST=j.rows;
 $('best').innerHTML=`<p>${j.total} combinations tested. <a href="/api/results.csv">Download all</a></p>`+table(['Buy','Sell','Holdings','Train CAGR','Test CAGR','Test drawdown',''],
  j.rows.map((r,i)=>[r.cfg.entry.join(' + '),sells(r.cfg),r.cfg.slots,pct(r.train.cagr),pct(r.test.cagr),pct(r.test.maxdd),`<button onclick="use(${i})">Use</button>`]))}catch(e){fail(e)}}
function use(i){const c=BEST[i].cfg;document.querySelectorAll('.entry').forEach(e=>e.checked=c.entry.includes(e.value));
 $('use_cap').checked=!!c.cap;if(c.cap)$('cap').value=c.cap;$('use_trail').checked=!!c.trail;if(c.trail)$('trail').value=c.trail;
 $('use_decay').checked=c.decay!==null;if(c.decay!==null)$('decay').value=c.decay;$('neutral_exit').checked=c.neutral_exit;
 ['stop_mode','stop_dist','arm','init_stop','cooldown'].forEach(k=>$(k).value=c[k]);$('slots').value=c.slots;runNow()}
async function refresh(){$('msg').textContent='Downloading...';try{const j=await api('/api/refresh',{});$('msg').textContent='Prices updated to '+j.last}catch(e){fail(e)}}
</script></html>"""


@app.get("/")
def index():
    import json
    return PAGE.replace("__TICKERS__", json.dumps(bs.TICKERS))


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=8090)
