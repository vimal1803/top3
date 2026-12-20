"""Backtest every entry/exit combination of the Alpha Aggressor signals.

Run:  pip install yfinance pandas numpy
      python backtest_signals.py              # downloads and caches prices.csv / volumes.csv
      python backtest_signals.py --cost 0.25  # cost per side, in percent

Signal at day t close -> trade filled at day t+1 close (no look-ahead).
"""
import argparse
import itertools
import os

import numpy as np
import pandas as pd

TICKERS = [
    "BANKBEES.NS", "PSUBNKBEES.NS", "ITBEES.NS", "PHARMABEES.NS", "AUTOIETF.NS",
    "FMCGIETF.NS", "METALIETF.NS", "CONSUMBEES.NS", "MOREALTY.NS", "INFRABEES.NS",
    "CPSEETF.NS", "OIL.NS", "MODEFENCE.NS", "ALPHA.NS", "MOMENTUM.NS",
    "MIDCAPETF.NS", "EVINDIA.NS",
]  # NOTE: OIL.NS is the Oil India share, not an ETF
BENCH, VIX = "^CRSLDX", "^INDIAVIX"
PRICES, VOLS = "prices.csv", "volumes.csv"      

PARA, TRAIL, DECAY = "PARABOLIC EXIT", "TRAILING STOP", "MOMENTUM DECAY"
BUY, ACC, NEU = "STRONG BUY", "ACCUMULATING", "NEUTRAL"


def load(period):
    if os.path.exists(PRICES) and os.path.exists(VOLS):
        print(f"Using cached {PRICES} / {VOLS} (delete them to refresh)")
        read = lambda f: pd.read_csv(f, index_col=0, parse_dates=True)
        return read(PRICES), read(VOLS)
    import yfinance as yf
    raw = yf.download(TICKERS + [BENCH, VIX], period=period, interval="1d", progress=False, threads=True)
    close, vol = raw["Close"], raw["Volume"]
    close.to_csv(PRICES)
    vol.to_csv(VOLS)
    return close, vol


def curl(prices, bench, span):
    # identical to calculate_curl() in the app
    rs = prices / (bench + 1e-9) * 100
    s = rs.ewm(span=span, adjust=False).mean()
    ratio = 100 + (s - s.rolling(10).mean()) / (s.rolling(10).std() + 1e-9)
    d = ratio.diff()
    mom = 100 + (d - d.rolling(5).mean()) / (d.rolling(5).std() + 1e-9)
    return mom.diff()


def signals(close, vol):
    """Return (signal table, monthly-curl table) for every day and ticker."""
    close = close[close[BENCH].notna()].copy()
    close[[BENCH, VIX]] = close[[BENCH, VIX]].ffill()
    sig = pd.DataFrame(None, index=close.index, columns=TICKERS, dtype=object)
    rank = pd.DataFrame(np.nan, index=close.index, columns=TICKERS)
    for t in TICKERS:
        if t not in close or close[t].count() < 40:
            print(f"  skipped {t}: not enough data")
            continue
        p = close[t].loc[close[t].first_valid_index():].ffill()
        b, v = close[BENCH].loc[p.index], close[VIX].loc[p.index]
        mc, wc, dc = curl(p, b, 20), curl(p, b, 5), curl(p, b, 3)
        ds = dc.ewm(span=3, adjust=False).mean()
        ema20 = p.ewm(span=20, adjust=False).mean()
        ema3 = p.ewm(span=3, adjust=False).mean()
        dist = p / ema20

        entry_v = np.select([v >= 18, v >= 14], [0.4 * 1.8, 0.4 * 1.2], 0.4)
        decay_t = np.where(v >= 18, 0.0, -0.05)
        cap = np.where(v >= 18, 1.03, 1.06)
        trend = (wc > 0) | (mc > 0)

        out = np.select(
            [dist >= cap,
             (p < ema3) & (dist > 1.01),
             (ds < decay_t) & (dist > 1.02),
             (ds > entry_v) & (ds > ds.shift()) & trend & (p <= (ema20 * 1.05).round(2)),
             (ds > 0) & trend],
            [PARA, TRAIL, DECAY, BUY, ACC], NEU)
        s = pd.Series(out, index=p.index, dtype=object)
        s.iloc[:30] = None  # warm-up
        sig.loc[p.index, t] = s
        rank.loc[p.index, t] = mc
    return sig, rank


def simulate(sig, rank, rets, entry, exit_, slots, cost):
    S, R = sig.to_numpy(), np.nan_to_num(rank.to_numpy(), nan=-1e9)
    is_in = np.isin(S, list(entry))
    is_out = np.isin(S, list(exit_)) if exit_ else np.zeros(S.shape, bool)
    W = np.zeros(S.shape)
    held = np.zeros(S.shape[1], bool)
    trades = 0
    for i in range(len(S)):
        held &= ~is_out[i]
        free = slots - held.sum()
        if free > 0:
            c = np.flatnonzero(is_in[i] & ~held)
            c = c[np.argsort(-R[i, c], kind="stable")][:free]
            held[c] = True
            trades += len(c)
        W[i, held] = 1.0 / slots
    W = pd.DataFrame(W, index=sig.index, columns=sig.columns).shift(1).fillna(0)  # filled next close
    turnover = W.diff().abs().sum(axis=1).fillna(0)
    daily = (W.shift(1) * rets).sum(axis=1) - turnover * cost
    return daily, trades, W.sum(axis=1).mean()


def stats(d):
    if len(d) < 2:
        return dict(total=np.nan, cagr=np.nan, maxdd=np.nan, sharpe=np.nan)
    eq = (1 + d).cumprod()
    return dict(
        total=(eq.iloc[-1] - 1) * 100,
        cagr=(eq.iloc[-1] ** (252 / len(d)) - 1) * 100,
        maxdd=(eq / eq.cummax().clip(lower=1) - 1).min() * 100,
        sharpe=d.mean() / d.std() * np.sqrt(252) if d.std() > 0 else 0.0,
    )


def subsets(items, allow_empty):
    for r in range(0 if allow_empty else 1, len(items) + 1):
        yield from itertools.combinations(items, r)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--period", default="8y")
    ap.add_argument("--cost", type=float, default=0.15, help="percent per side")
    ap.add_argument("--train", type=float, default=0.6, help="share of history used to pick the rule")
    a = ap.parse_args()

    close, vol = load(a.period)
    sig, rank = signals(close, vol)
    px = close.reindex(index=sig.index, columns=TICKERS).ffill()
    rets = px.pct_change(fill_method=None)

    bad = rets.stack()
    bad = bad[bad.abs() > 0.20]
    if len(bad):
        print("\nWARNING: daily moves over 20% (check for unadjusted splits / bad ticks):")
        print(bad.to_string())
    rets = rets.fillna(0)

    start = sig.notna().sum(axis=1).ge(8).idxmax()  # need at least 8 live names
    days = sig.index[sig.index >= start]
    cut = days[int(len(days) * a.train)]
    print(f"\nTrain {days[0]:%Y-%m-%d} to {cut:%Y-%m-%d} | Test after that to {days[-1]:%Y-%m-%d}")
    sig, rank, rets = sig.loc[days], rank.loc[days], rets.loc[days]

    rows = []
    for entry in subsets([BUY, ACC, NEU], False):
        for exit_ in subsets([PARA, TRAIL, DECAY, NEU], True):
            if set(entry) & set(exit_):
                continue
            for slots in (3, 5, len(TICKERS)):
                d, n, expo = simulate(sig, rank, rets, entry, exit_, slots, a.cost / 100)
                row = dict(entry=" + ".join(entry), exit=" + ".join(exit_) or "never",
                           slots=slots, trades=n, invested_pct=expo * 100)
                for name, part in (("train", d[d.index <= cut]), ("test", d[d.index > cut]), ("full", d)):
                    row.update({f"{name}_{k}": v for k, v in stats(part).items()})
                rows.append(row)

    res = pd.DataFrame(rows).sort_values("train_cagr", ascending=False).round(2)
    res.to_csv("backtest_results.csv", index=False)

    cols = ["entry", "exit", "slots", "trades", "train_cagr", "train_maxdd",
            "test_cagr", "test_maxdd", "test_sharpe"]
    print("\nTOP 10 BY TRAIN RETURN (judge them on the test columns)")
    print(res[cols].head(10).to_string(index=False))

    print("\nBENCHMARKS (test period)")
    bench = close.loc[days, BENCH].pct_change(fill_method=None).fillna(0)
    ew = rets.where(sig.notna()).mean(axis=1).fillna(0)
    for name, d in (("Nifty 500 buy & hold", bench), ("Equal-weight all names", ew)):
        s = stats(d[d.index > cut])
        print(f"  {name:24s} CAGR {s['cagr']:7.2f}%  max drawdown {s['maxdd']:7.2f}%  Sharpe {s['sharpe']:.2f}")
    print(f"\nAll {len(res)} combinations saved to backtest_results.csv")


if __name__ == "__main__":
    main()
