/**
 * Pulls the top 3 recommendations from your Render app into a Google Sheet.
 * 1. Extensions > Apps Script, paste this file, fill in BASE_URL.
 * 2. Run updateTop3 once (approve access), then add a time trigger: Triggers > Add > updateTop3 > Day timer > 5pm to 6pm.
 *    NSE closes 3:30pm IST; the app refreshes after 4:15pm IST. A free Render app sleeps when idle, so the first call
 *    may wait while it wakes and rebuilds; this script retries for about 5 minutes.
 */
const BASE_URL = 'https://YOUR-APP.onrender.com';
const SHEET_NAME = 'Top3';

function fetchTop3_() {
  const url = BASE_URL + '/api/top3';
  for (let i = 0; i < 6; i++) {
    const r = UrlFetchApp.fetch(url, { muteHttpExceptions: true });
    const code = r.getResponseCode();
    if (code === 200) return JSON.parse(r.getContentText());
    Utilities.sleep(50000);               // 202 warming up, or the server is waking: wait and retry
  }
  throw new Error('The app did not return data in time. Try again in a few minutes.');
}

function updateTop3() {
  const d = fetchTop3_();
  const ss = SpreadsheetApp.getActiveSpreadsheet();
  const sh = ss.getSheetByName(SHEET_NAME) || ss.insertSheet(SHEET_NAME);
  sh.clearContents();
  sh.getRange(1, 1, 1, 6).setValues([['Data date', d.data_date, 'VIX', d.vix, 'Stale?', d.stale ? 'YES' : 'no']]);
  const head = ['Rank', 'Symbol', 'Action', 'Price', 'Stop', 'Signal', 'Size % of capital', 'Buys today?'];
  const rows = d.recommendations.map((r, i) => [i + 1, r.symbol, r.action, r.price, r.stop, r.signal, r.size_pct_of_capital, r.model_buys_today]);
  sh.getRange(3, 1, 1, head.length).setValues([head]).setFontWeight('bold');
  if (rows.length) sh.getRange(4, 1, rows.length, head.length).setValues(rows);
  else sh.getRange(4, 1).setValue(d.note);
  if (d.sell_now.length) sh.getRange(8, 1).setValue('Sell now: ' + d.sell_now.join(', '));
  return d;
}

/** Optional: email yourself the list. */
function emailTop3() {
  const d = updateTop3();
  const lines = d.recommendations.map((r, i) => (i + 1) + '. ' + r.symbol + ' @ ' + r.price + '  stop ' + r.stop + '  ' + r.signal);
  MailApp.sendEmail(Session.getActiveUser().getEmail(), 'Top 3 for ' + d.data_date, (lines.join('\n') || d.note) + (d.sell_now.length ? '\nSell: ' + d.sell_now.join(', ') : ''));
}

/** No script needed: in a Sheet cell, =IMPORTDATA("https://YOUR-APP.onrender.com/api/top3?format=csv") */
