# Deploy on Render (no passwords, no settings)

1. Put this folder in a GitHub repo.
2. Render > New > Blueprint > pick the repo > Apply.
3. Open the URL. First start takes 1 to 3 minutes (downloads prices, calculates).

## Always current
After each NSE close (about 4:15pm IST) the app re-downloads prices and recalculates. It checks every 10 minutes and on every page
or API request, which also wakes a sleeping free instance. If a download fails it shows the last good data and says so.

## API
- `GET /api/top3` JSON: top 3 buy candidates (price, stop, signal, size), plus `sell_now`, `data_date`, `stale`.
- `GET /api/top3?format=csv`, `GET /api/signals` (everything), `POST /api/refresh` (force a download).
- `202 warming_up` means it is still starting; try again shortly.

## Google Sheets / Apps Script
- Sheet cell: `=IMPORTDATA("https://<name>.onrender.com/api/top3?format=csv")`
- Script: paste `google_script.gs`, set `BASE_URL`, add a daily trigger between 5 and 6pm IST.

## The rule (edit `RULES` at the top of `app.py` to change it)
Buy Strong Buy + Neutral names; sell when the close is below EMA5; once up 5% trail a stop 3x the name's daily volatility;
initial stop 6%; 3 holdings; 5-day cooldown after a stop; 0.15% cost per side; fills at the next close.

## Good to know
Free plan sleeps after 15 minutes idle and its disk resets on restart; data is simply re-downloaded. Yahoo Finance sometimes limits
cloud servers; the app retries. Anyone with the URL can see the page and API. Not financial advice.
