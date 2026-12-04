"""
監控標的與均線的關係，在關鍵時刻以 Slack 私訊通知（SLACK_BOT_TOKEN / SLACK_CHANNEL）。

通知標的：QQQ、台股大盤加權指數(TAIEX)（TQQQ、0050、00631L 只在現況頁顯示報價）
`python check_ma200.py page` 產生 _site/index.html 現況頁(GitHub Pages)
通知時機：
1. 跌破 200MA（第 1 天）
2. 連續 1~3 天低於 200MA
3. 漲回 200MA（第 1 天）
4. 連續 1~3 天高於 200MA
5. 跌破 2 年線 (504MA) — 金字塔買入訊號
6. 跌破 3 年線 (756MA) — 金字塔加碼訊號
7. 提前買回：跌破 200MA 期間「20 日波動 < 25% 且收盤 > 50MA」連續 3 天成立 / 不成立（見 research/README.md）
   QQQ 不成立時持有原型（5A）；台股不成立時回到分層抄底部位
"""

import sys
import json
import html
import os
from datetime import datetime, timezone, timedelta
import urllib.request
from functools import lru_cache
import yfinance as yf
import pandas as pd


# ── 監控清單 ──────────────────────────────────────────────
ALL_TARGETS = {
    "us": [
        {"ticker": "QQQ", "name": "QQQ", "currency": "$", "trade": "TQQQ", "base": "QQQ", "early": True,
         "market": "美股", "strategy": "5A 提前買回"},
        {"ticker": "TQQQ", "name": "TQQQ", "currency": "$"},
    ],
    "tw": [
        {"ticker": "^TWII", "name": "台股大盤", "currency": "", "trade": "00631L.TW", "base": "0050.TW",
         "early": True, "layered": True, "market": "台股", "strategy": "分層抄底＋提前買回"},
        {"ticker": "0050.TW", "name": "0050", "currency": ""},
        {"ticker": "00631L.TW", "name": "00631L", "currency": ""},
    ],
}


def twse_quote(ticker):
    """證交所 MIS 即時報價 → (交易日, 價格)；盤中兩筆成交之間 z 為 "-"，改用最佳買賣價中間價"""
    code = "t00" if ticker == "^TWII" else ticker.removesuffix(".TW")
    url = f"https://mis.twse.com.tw/stock/api/getStockInfo.jsp?ex_ch=tse_{code}.tw&json=1&delay=0"
    with urllib.request.urlopen(url, timeout=10) as r:
        m = json.load(r)["msgArray"][0]
    if m.get("z", "-") != "-":
        price = float(m["z"])
    else:
        quotes = [float(q.split("_")[0]) for q in (m.get("b"), m.get("a")) if q and q.split("_")[0]]
        price = sum(quotes) / len(quotes)
    return pd.Timestamp(m["d"]), price


def fill_recent(ticker, close):
    """Yahoo 日線最近幾天常是 NaN 或整列缺漏：用小時線補；最後一天用即時價(台股證交所、美股 Yahoo，收盤後即收盤價)"""
    hourly = yf.download(ticker, period="5d", interval="1h", progress=False)["Close"].squeeze().dropna()
    recent = hourly.groupby(hourly.index.tz_localize(None).normalize()).last()
    day, price = recent.index[-1], None
    if ticker == "^TWII" or ticker.endswith(".TW"):
        try:
            day, price = twse_quote(ticker)
        except Exception as e:
            print(f"  {ticker} 證交所報價失敗，改用 Yahoo: {e!r}")
    if price is None:
        price = yf.Ticker(ticker).fast_info["lastPrice"]
    out = close.dropna().combine_first(recent)
    out.loc[day] = price
    return out.sort_index()


@lru_cache
def load_history(ticker):
    data = yf.download(ticker, period="5y", progress=False)
    if isinstance(data.columns, pd.MultiIndex):
        data.columns = data.columns.get_level_values(0)
    data = fill_recent(ticker, data["Close"]).to_frame("Close")

    data["MA50"] = data["Close"].rolling(50).mean()
    data["MA200"] = data["Close"].rolling(200).mean()
    data["MA504"] = data["Close"].rolling(504).mean()
    data["MA756"] = data["Close"].rolling(756).mean()
    data["VOL20"] = data["Close"].pct_change().rolling(20).std() * 252 ** 0.5
    data.dropna(subset=["MA200"], inplace=True)
    data["above"] = data["Close"] > data["MA200"]
    return data


def confirmed(cond, days=3):
    """條件連續 days 天成立才轉 True、連續 days 天不成立才轉 False"""
    run = cond.groupby((cond != cond.shift()).cumsum()).cumcount() + 1
    st = pd.Series(pd.NA, index=cond.index, dtype="object")
    st[(run == days) & cond] = True
    st[(run == days) & ~cond] = False
    st.iloc[0] = bool(cond.iloc[0])
    return st.ffill().astype(bool)


def signal_masks(data, early=False):
    """跌破 200MA 確認後到站上 200MA 確認前為一輪，2 年線 / 3 年線各只取該輪第一次跌破（買完資金就用完）"""
    close, above = data["Close"], data["above"]
    confirm = (above == above.shift(1)) & (above == above.shift(2)) & (above != above.shift(3))
    confirm.iloc[:3] = False
    sell, rebuy = confirm & ~above, confirm & above
    in_round = sell.where(sell | rebuy).ffill().fillna(0).astype(bool)
    was_in_round = in_round.shift(1, fill_value=False)
    sell, rebuy = sell & ~was_in_round, rebuy & was_in_round
    round_id = sell.cumsum()

    def first_in_round(mask):
        m = mask.fillna(False) & in_round
        return m & (m.groupby(round_id).cumsum() == 1)

    masks = {
        "跌破 200MA": sell,
        "站上 200MA": rebuy,
        "跌破 2 年線": first_in_round(close <= data["MA504"]),
        "跌破 3 年線": first_in_round(close <= data["MA756"]),
    }
    if early:
        # 跌破確認當下條件已成立時，當天就是提前買回（等於續抱槓桿）
        on = in_round & confirmed((data["VOL20"] < 0.25) & (close > data["MA50"]))
        prev = on.shift(1, fill_value=False)
        masks["提前買回"] = on & ~prev
        masks["取消提前買回"] = ~on & prev & in_round
    return masks


def get_status(ticker, name, early=False):
    """下載資料並計算 200MA / 504MA / 756MA 狀態"""
    data = load_history(ticker)
    signals = signal_masks(data, early)
    recent = data.tail(10).copy()

    today = recent.iloc[-1]
    today_above = bool(today["above"])
    today_close = float(today["Close"])
    today_ma200 = float(today["MA200"])
    # 直接由 DatetimeIndex 取得日期，避免依賴 reset_index() 後的欄位名稱
    # (不同 yfinance/pandas 版本下該欄位名稱可能不是 "Date")
    today_date = pd.Timestamp(recent.index[-1]).strftime("%Y-%m-%d")
    diff_pct = (today_close / today_ma200 - 1) * 100

    # 連續幾天在同一側
    streak = 1
    current_side = recent.iloc[-1]["above"]
    for i in range(len(recent) - 2, -1, -1):
        if recent.iloc[i]["above"] == current_side:
            streak += 1
        else:
            break

    yesterday_above = bool(recent.iloc[-2]["above"]) if len(recent) >= 2 else today_above

    # 2 年線 / 3 年線狀態
    today_ma504 = float(today["MA504"]) if pd.notna(today["MA504"]) else None
    today_ma756 = float(today["MA756"]) if pd.notna(today["MA756"]) else None
    yesterday = recent.iloc[-2] if len(recent) >= 2 else today

    return {
        "name": name,
        "date": today_date,
        "close": today_close,
        "ma200": today_ma200,
        "diff_pct": diff_pct,
        "above": today_above,
        "yesterday_above": yesterday_above,
        "trend": bool(confirmed(data["above"]).iloc[-2]),
        "streak": streak,
        "ma504": today_ma504,
        "ma756": today_ma756,
        "yesterday_close": float(yesterday["Close"]),
        "buy504": bool(signals["跌破 2 年線"].iloc[-1]),
        "buy756": bool(signals["跌破 3 年線"].iloc[-1]),
        "early_buy": early and bool(signals["提前買回"].iloc[-1]),
        "early_cancel": early and bool(signals["取消提前買回"].iloc[-1]),
        "ma50": float(today["MA50"]),
        "vol20": float(today["VOL20"]),
        "last3": [
            (pd.Timestamp(d).strftime("%Y-%m-%d"), float(r["Close"]), float(r["MA200"]))
            for d, r in recent.tail(3).iterrows()
        ],
    }


def slack_dm(text):
    req = urllib.request.Request(
        "https://slack.com/api/chat.postMessage",
        data=json.dumps({"channel": os.environ["SLACK_CHANNEL"], "text": text}).encode(),
        headers={"Authorization": f"Bearer {os.environ['SLACK_BOT_TOKEN']}",
                 "Content-Type": "application/json; charset=utf-8"},
    )
    with urllib.request.urlopen(req, timeout=30) as r:
        res = json.load(r)
    if not res.get("ok"):
        raise RuntimeError(f"Slack 發送失敗: {res.get('error')}")


def check_alerts(status, currency, layered=False):
    """根據狀態產生通知列表"""
    name = status["name"]
    alerts = []
    trend = status["trend"]

    # 0. 確認前就回到原趨勢那側：觀察取消，不是新的穿越
    if status["above"] != status["yesterday_above"] and status["above"] == trend:
        alerts.append({
            "title": f"↩️ {name} {'站回' if trend else '跌回'} 200MA {'上方' if trend else '下方'} ({status['date']})",
            "emoji": "↩️",
            "event": f"{'跌破' if trend else '站上'} 200MA 未連續 3 天，趨勢未轉換",
            "action": f"觀察取消，維持{'站上' if trend else '跌破'} 200MA 的部位",
        })

    # 1. 今天跌破 200MA
    if status["yesterday_above"] and not status["above"] and trend:
        alerts.append({
            "title": f"⚠️ {name} 跌破 200MA ({status['date']})",
            "emoji": "⚠️",
            "event": "跌破 200 日均線（第 1 天）",
            "action": "開始觀察，連續 3 天則確認趨勢轉換",
        })

    # 2. 連續 1~3 天低於 200MA
    if not status["above"] and trend and 1 <= status["streak"] <= 3:
        labels = {1: "第 1 天", 2: "第 2 天", 3: "第 3 天 ✅ 確認"}
        urgency = {1: "🟡", 2: "🟠", 3: "🔴"}
        action_map = {
            1: "持續觀察中",
            2: "明天若仍低於 200MA 將觸發 3 天確認訊號",
            3: "3 天確認訊號觸發！考慮操作",
        }
        if status["streak"] >= 2 or not (status["yesterday_above"] and not status["above"]):
            alerts.append({
                "title": f"{urgency[status['streak']]} {name} 低於 200MA {labels[status['streak']]} ({status['date']})",
                "emoji": urgency[status["streak"]],
                "event": f"低於 200 日均線（{labels[status['streak']]}）",
                "action": action_map[status["streak"]],
            })

    # 3. 今天漲回 200MA
    if not status["yesterday_above"] and status["above"] and not trend:
        alerts.append({
            "title": f"📈 {name} 漲回 200MA ({status['date']})",
            "emoji": "📈",
            "event": "漲回 200 日均線（第 1 天）",
            "action": "開始觀察，連續 3 天則確認趨勢轉換",
        })

    # 4. 連續 1~3 天高於 200MA
    if status["above"] and not trend and 1 <= status["streak"] <= 3:
        labels = {1: "第 1 天", 2: "第 2 天", 3: "第 3 天 ✅ 確認"}
        urgency = {1: "📈", 2: "📊", 3: "🟢"}
        action_map = {
            1: "持續觀察中",
            2: "明天若仍高於 200MA 將觸發 3 天確認訊號",
            3: "3 天確認訊號觸發！考慮操作",
        }
        if status["streak"] >= 2 or not (not status["yesterday_above"] and status["above"]):
            alerts.append({
                "title": f"{urgency[status['streak']]} {name} 站上 200MA {labels[status['streak']]} ({status['date']})",
                "emoji": urgency[status["streak"]],
                "event": f"高於 200 日均線（{labels[status['streak']]}）",
                "action": action_map[status["streak"]],
            })

    # 5. 跌破 2 年線 (504MA) — 金字塔買入訊號
    if status["ma504"] is not None:
        today_below_504 = status["close"] <= status["ma504"]
        yesterday_below_504 = status["yesterday_close"] <= status["ma504"]
        if status["buy504"]:
            diff_504 = (status["close"] / status["ma504"] - 1) * 100
            alerts.append({
                "title": f"🔻 {name} 跌破 2 年線 504MA ({status['date']})",
                "emoji": "🔻",
                "event": f"跌破 2 年線 (504 日均線)",
                "action": "金字塔買入訊號！考慮買入第一層倉位",
                "extra_rows": f"2 年線 (504MA)：{currency}{status['ma504']:.2f}\n距 2 年線：{diff_504:+.2f}%",
            })
        elif not today_below_504 and yesterday_below_504:
            diff_504 = (status["close"] / status["ma504"] - 1) * 100
            alerts.append({
                "title": f"↩️ {name} 漲回 2 年線 504MA ({status['date']})",
                "emoji": "↩️",
                "event": f"漲回 2 年線 (504 日均線) 上方",
                "action": "價格已回到 2 年線上方",
                "extra_rows": f"2 年線 (504MA)：{currency}{status['ma504']:.2f}\n距 2 年線：{diff_504:+.2f}%",
            })

    # 6. 跌破 3 年線 (756MA) — 金字塔加碼訊號
    if status["ma756"] is not None:
        today_below_756 = status["close"] <= status["ma756"]
        yesterday_below_756 = status["yesterday_close"] <= status["ma756"]
        if status["buy756"]:
            diff_756 = (status["close"] / status["ma756"] - 1) * 100
            alerts.append({
                "title": f"⬇️ {name} 跌破 3 年線 756MA ({status['date']})",
                "emoji": "⬇️",
                "event": f"跌破 3 年線 (756 日均線)",
                "action": "金字塔加碼訊號！考慮買入剩餘全部倉位",
                "extra_rows": f"3 年線 (756MA)：{currency}{status['ma756']:.2f}\n距 3 年線：{diff_756:+.2f}%",
            })
        elif not today_below_756 and yesterday_below_756:
            diff_756 = (status["close"] / status["ma756"] - 1) * 100
            alerts.append({
                "title": f"↩️ {name} 漲回 3 年線 756MA ({status['date']})",
                "emoji": "↩️",
                "event": f"漲回 3 年線 (756 日均線) 上方",
                "action": "價格已回到 3 年線上方",
                "extra_rows": f"3 年線 (756MA)：{currency}{status['ma756']:.2f}\n距 3 年線：{diff_756:+.2f}%",
            })

    # 7. 提前買回（5A）
    early_rows = (f"50 日均線：{currency}{status['ma50']:.2f}\n"
                  f"20 日年化波動：{status['vol20'] * 100:.1f}%（門檻 25%）")
    if status["early_buy"]:
        alerts.append({
            "title": f"🚀 {name} 提前買回 ({status['date']})",
            "emoji": "🚀",
            "event": "跌破 200MA 期間，20 日波動 < 25% 且站上 50MA 連續 3 天",
            "action": ("提前買回訊號！現金全部換成槓桿（若今天剛確認跌破 200MA，則續抱槓桿不賣）" if layered
                       else "提前買回訊號！原型換回槓桿（若今天剛確認跌破 200MA，則續抱槓桿不換）"),
            "extra_rows": early_rows,
        })
    if status["early_cancel"]:
        alerts.append({
            "title": f"↩️ {name} 取消提前買回 ({status['date']})",
            "emoji": "↩️",
            "event": "提前買回條件連續 3 天不成立",
            "action": ("回到分層抄底部位：未破 2 年線→全部賣成現金；已破 2 年線→留槓桿 50%；已破 3 年線→續抱槓桿" if layered
                       else "槓桿換回原型"),
            "extra_rows": early_rows,
        })

    return alerts


def pct(close, ma):
    if ma is None:
        return '<span class="muted">資料不足</span>'
    d = (close / ma - 1) * 100
    return f'<span class="{"up" if d > 0 else "down"}">{d:+.2f}%</span>'


def gap(close, level, of=None):
    if level is None or pd.isna(level):
        return '<span class="muted">資料不足</span>'
    d = (level / close - 1) * 100
    live = f' data-level="{float(level)}" data-of="{html.escape(of)}"' if of else ""
    return f'<span class="{"up" if d > 0 else "down"}"{live}>{d:+.1f}%</span>'


def fmt_date(d):
    return f"{pd.Timestamp(d):%Y-%m-%d}" if d is not None else "—"


CHART_LINES = [("Close", "收盤", "--s-close"), ("MA50", "50MA", "--s1"), ("MA200", "200MA", "--s2"),
               ("MA504", "2 年線", "--s3"), ("MA756", "3 年線", "--s4")]


def render_chart(data, in_round, early, c, of, days=250):
    d = data.tail(days)
    lines = [l for l in CHART_LINES if l[0] != "MA50" or early]
    vals = d[[l[0] for l in lines]]
    lo, hi = float(vals.min().min()), float(vals.max().max())
    W, H, n = 1000, 300, len(d)
    x = lambda i: i / (n - 1) * W
    y = lambda v: (hi - v) / (hi - lo) * H
    svg = []
    band = in_round.reindex(d.index).fillna(False).to_numpy()
    i = 0
    while i < n:
        if band[i]:
            j = i
            while j + 1 < n and band[j + 1]:
                j += 1
            svg.append(f'<rect x="{x(i):.1f}" y="0" width="{max(x(j) - x(i), 2):.1f}" height="{H}" class="band"/>')
            i = j
        i += 1
    for col, _, var in lines:
        pts = " ".join(f"{x(k):.1f},{y(v):.1f}" for k, v in enumerate(d[col]) if pd.notna(v))
        svg.append(f'<polyline data-col="{col}" points="{pts}" fill="none" stroke="var({var})" '
                   f'stroke-width="{2 if col == "Close" else 1.5}" vector-effect="non-scaling-stroke"/>')
    series = {col: [None if pd.isna(v) else round(float(v), 2) for v in d[col]] for col, _, _ in lines}
    payload = json.dumps({"dates": [f"{t:%Y-%m-%d}" for t in d.index], "c": c, "s": series,
                          "lo": lo, "hi": hi, "H": H})
    legend = "".join(f'<span><i style="background:var({var})"></i>{label} <b data-k="{col}"></b></span>'
                     for col, label, var in lines)
    return f"""<div class="chart" data-of="{html.escape(of)}">
<div class="legend"><span class="muted" data-k="date"></span>{legend}</div>
<svg viewBox="0 0 {W} {H}" preserveAspectRatio="none" role="img" aria-label="近一年收盤與均線">
{''.join(svg)}<line class="cross" x1="0" x2="0" y1="0" y2="{H}" visibility="hidden"/></svg>
<div class="axis muted"><span>{d.index[0]:%Y-%m-%d}</span><span>紅底：跌破 200MA 期間</span><span>{d.index[-1]:%Y-%m-%d}</span></div>
<script type="application/json">{payload}</script>
</div>"""


def render_market(item, by_ticker):
    early = item.get("early", False)
    layered = item.get("layered", False)
    data = load_history(item["ticker"])
    masks = signal_masks(data, early)
    last = {k: (v[v].index[-1] if v.any() else None) for k, v in masks.items()}
    sell, rebuy = masks["跌破 200MA"], masks["站上 200MA"]
    in_round = sell.where(sell | rebuy).ffill().fillna(False).astype(bool)
    now = in_round.iloc[-1]
    start = last["跌破 200MA"] if now else None
    hit = lambda k: now and last.get(k) is not None and last[k] >= start
    early_on = early and hit("提前買回") and not (
        last["取消提前買回"] is not None and last["取消提前買回"] > last["提前買回"])

    today = data.iloc[-1]
    close, c = float(today["Close"]), item["currency"]
    lev, base = by_ticker[item["trade"]], by_ticker[item["base"]]

    if hit("跌破 3 年線"):
        tier = f"{lev['name']} 100%"
    elif hit("跌破 2 年線"):
        tier = f"{lev['name']} 50%＋現金 50%"
    else:
        tier = "現金 100%"
    if not now:
        hold, why = f"{lev['name']} 100%", "200MA 之上"
    elif early_on:
        hold, why = f"{lev['name']} 100%", "提前買回中"
    elif early and not layered:
        hold, why = f"{base['name']} 100%", "跌破 200MA，等提前買回或站回 200MA"
    elif hit("跌破 3 年線"):
        hold, why = tier, "已跌破 3 年線，現金全數買入"
    elif hit("跌破 2 年線"):
        hold, why = tier, "已跌破 2 年線，買入一半" + ("，等提前買回補滿" if early else "")
    else:
        hold, why = tier, "跌破 200MA，等提前買回或 2 年線 / 3 年線" if early else "跌破 200MA，等 2 年線 / 3 年線"

    above = data["above"]
    streak = int(above.groupby((above != above.shift()).cumsum()).cumcount().iloc[-1]) + 1
    side_now = bool(above.iloc[-1])
    notes = [k for k, v in masks.items() if v.iloc[-1]]
    if side_now == now and streak < 3:
        notes.append(f"{'站上' if side_now else '跌破'} 200MA 確認中（第 {streak}/3 天）")
    banner = (f'<p class="banner">今天：{"、".join(notes)}</p>' if notes else "")

    rows = []
    if now:
        rows.append(("站上 200MA", f"{c}{today['MA200']:,.2f}", gap(close, today["MA200"], item["ticker"]),
                     f"換回 {lev['name']}"))
    else:
        rows.append(("跌破 200MA", f"{c}{today['MA200']:,.2f}", gap(close, today["MA200"], item["ticker"]),
                     f"換成 {base['name']}" if early and not layered else "賣成現金"))
    if early:
        vol = float(today["VOL20"])
        cond = f"50MA {c}{today['MA50']:,.2f}・波動 {vol * 100:.0f}%（需 &lt; 25%）"
        if early_on:
            rows.append(("取消提前買回", cond, "—", f"回到 {tier}" if layered else f"換回 {base['name']}"))
        else:
            rows.append(("提前買回", cond, gap(close, today["MA50"], item["ticker"]),
                         f"換回 {lev['name']}" + ("" if now else "（僅跌破期間）")))
    for k, col, act in (("跌破 2 年線", "MA504", "金字塔第一層"), ("跌破 3 年線", "MA756", "金字塔加碼")):
        if hit(k):
            rows.append((k, f"本輪 {fmt_date(last[k])} 已觸發", "✓", act))
        else:
            lvl = today[col]
            rows.append((k, f"{c}{lvl:,.2f}" if pd.notna(lvl) else "—", gap(close, lvl, item["ticker"]),
                         act + ("" if now else "（僅跌破期間）")))
    next_rows = "".join(f"<tr><td>{a}</td><td>{b}</td><td>{g}</td><td class=\"muted\">{act}</td></tr>"
                        for a, b, g, act in rows)

    trade = load_history(lev["ticker"])["Close"]
    t_now = float(trade.iloc[-1])
    hist = []
    for label, date in last.items():
        price = trade.asof(date) if date is not None else None
        if price is None or pd.isna(price):
            hist.append(f"<tr><td>{label}</td><td>{fmt_date(date)}</td><td>—</td><td>—</td></tr>")
        else:
            hist.append(f"<tr><td>{label}</td><td>{fmt_date(date)}</td><td>{lev['currency']}{price:,.2f}</td>"
                        f"<td>{pct(t_now, float(price))}</td></tr>")

    def quote(q, tag="span", big=False):
        px = load_history(q["ticker"])["Close"]
        cls = ' class="price-big"' if big else ""
        return (f"<{tag}{cls} data-q=\"{html.escape(q['ticker'])}\" data-c=\"{q['currency']}\">"
                + ("" if big else f"<b>{html.escape(q['name'])}</b> ")
                + f"<span class=\"p\">{q['currency']}{px.iloc[-1]:,.2f}</span> "
                f"<span class=\"c\">{pct(float(px.iloc[-1]), float(px.iloc[-2]))}</span></{tag}>")

    quotes = "".join(quote(x) for x in (base, lev) if x is not item)

    return f"""<section class="card">
<div class="head"><h2>{html.escape(item['market'])}</h2><span class="muted">{html.escape(item['strategy'])}・{data.index[-1]:%Y-%m-%d}</span></div>
<div class="stats">
<div><p class="label muted">目前部位</p><p class="hold">{hold}</p></div>
<div><p class="label muted">{html.escape(item['name'])} 即時</p>{quote(item, "p", big=True)}</div>
</div>
<p class="muted">{why}{f"（本輪自 {fmt_date(start)} 起）" if now else ""}</p>
{banner}
<div class="quotes">{quotes}</div>
<p class="live muted" data-live="{html.escape(item['ticker'])}">即時報價載入中…</p>
<h3>下一個訊號（{html.escape(item['name'])} 距離）</h3>
<table><tr><th>訊號</th><th>條件</th><th>距離</th><th>動作</th></tr>{next_rows}</table>
<h3>近一年走勢</h3>
{render_chart(data, in_round, early, c, item["ticker"])}
<h3>上次訊號（{html.escape(lev['name'])} 當時價）</h3>
<table><tr><th>訊號</th><th>日期</th><th>{html.escape(lev['name'])}</th><th>至今</th></tr>{''.join(hist)}</table>
</section>"""


PAGE_CSS = """
:root{--bg:#f6f7f9;--fg:#1d2330;--card:#fff;--muted:#6b7280;--line:#e5e7eb;--up:#0f8a4b;--down:#c62828;
--band:rgba(198,40,40,.07);--banner:#fff4e5;--s-close:#1d2330;--s1:#257de0;--s2:#f47230;--s3:#00b894;--s4:#f2a600}
@media (prefers-color-scheme:dark){:root:not([data-theme="light"]){--bg:#111418;--fg:#e6e8eb;--card:#1b1f25;--muted:#9aa3ad;
--line:#2c323a;--up:#4cc38a;--down:#ff6b6b;--band:rgba(255,107,107,.09);--banner:#3a2a12;--s-close:#e6e8eb;
--s1:#338ced;--s2:#e76624;--s3:#00a888;--s4:#d28e05}}
body{margin:0;padding:16px;background:var(--bg);color:var(--fg);font-family:system-ui,sans-serif}
header,main{max-width:1100px;margin:auto}
main{display:grid;gap:16px;grid-template-columns:repeat(auto-fit,minmax(min(100%,460px),1fr))}
h1{margin:0 0 4px;font-size:1.4rem} header p{margin:0 0 16px}
.card{background:var(--card);border:1px solid var(--line);border-radius:12px;padding:16px;min-width:0}
.head{display:flex;justify-content:space-between;align-items:baseline;gap:8px;flex-wrap:wrap}
h2{margin:0;font-size:1.2rem} h3{font-size:.9rem;margin:20px 0 6px}
.label{margin:12px 0 0;font-size:.8rem} .hold{font-size:1.8rem;font-weight:650;margin:2px 0}
.stats{display:flex;flex-wrap:wrap;gap:0 40px}
.price-big{margin:2px 0;font-variant-numeric:tabular-nums} .price-big .p{font-size:1.8rem;font-weight:650}
.price-big .c{font-size:1.1rem;font-weight:600;margin-left:4px}
.flash{animation:flash 1.2s ease-out} @keyframes flash{from{background:var(--banner)}to{background:transparent}}
p{margin:0} .muted{color:var(--muted)}
.banner{margin-top:10px;padding:8px 10px;border-radius:8px;background:var(--banner);font-weight:500}
.live{font-size:.8rem;margin-top:4px}
.quotes{display:flex;flex-wrap:wrap;gap:4px 16px;margin-top:12px;font-size:.9rem;font-variant-numeric:tabular-nums}
table{width:100%;border-collapse:collapse;font-size:.88rem;font-variant-numeric:tabular-nums}
th,td{padding:5px 0 5px 8px;border-bottom:1px solid var(--line);text-align:right}
th:first-child,td:first-child{text-align:left;padding-left:0;white-space:nowrap} th{font-weight:500;color:var(--muted)}
.up{color:var(--up)} .down{color:var(--down)}
.chart svg{display:block;width:100%;height:220px;touch-action:none} .band{fill:var(--band)}
.cross{stroke:var(--muted);stroke-width:1;vector-effect:non-scaling-stroke}
.legend{display:flex;flex-wrap:wrap;gap:2px 12px;font-size:.8rem;margin-bottom:4px;font-variant-numeric:tabular-nums}
.legend i{display:inline-block;width:10px;height:3px;border-radius:2px;vertical-align:middle;margin-right:4px}
.axis{display:flex;justify-content:space-between;font-size:.75rem;margin-top:2px}
"""

PAGE_JS = """
document.querySelectorAll('.chart').forEach(el => {
  const d = JSON.parse(el.querySelector('script').textContent), svg = el.querySelector('svg'),
        cross = el.querySelector('.cross'), n = d.dates.length;
  const show = i => {
    el.querySelector('[data-k=date]').textContent = d.dates[i];
    for (const k in d.s) {
      const v = d.s[k][i];
      el.querySelector(`[data-k=${k}]`).textContent = v == null ? '—' : d.c + v.toLocaleString(undefined, {minimumFractionDigits: 2, maximumFractionDigits: 2});
    }
  };
  svg.addEventListener('pointermove', e => {
    const r = svg.getBoundingClientRect(), i = Math.max(0, Math.min(n - 1, Math.round((e.clientX - r.left) / r.width * (n - 1))));
    cross.setAttribute('x1', i / (n - 1) * 1000); cross.setAttribute('x2', i / (n - 1) * 1000);
    cross.setAttribute('visibility', 'visible'); show(i);
  });
  svg.addEventListener('pointerleave', () => { cross.setAttribute('visibility', 'hidden'); show(n - 1); });
  show(n - 1);
  el.setLast = (v, day) => {
    if (day !== d.dates[n - 1]) return;
    d.s.Close[n - 1] = Math.round(v * 100) / 100;
    const line = el.querySelector('[data-col=Close]'), pts = line.getAttribute('points').split(' ');
    const y = Math.max(0, Math.min(d.H, (d.hi - v) / (d.hi - d.lo) * d.H));
    pts[pts.length - 1] = `1000,${y.toFixed(1)}`;
    line.setAttribute('points', pts.join(' '));
    show(n - 1);
  };
});

const QUOTE_URL = 'https://stock-notify-quote.roylin-ee1.workers.dev/';
const money = (c, v) => c + v.toLocaleString(undefined, {minimumFractionDigits: 2, maximumFractionDigits: 2});
const signed = (v, digits) => `<span class="${v > 0 ? 'up' : 'down'}">${v > 0 ? '+' : ''}${v.toFixed(digits)}%</span>`;
async function live() {
  let d;
  try { d = await (await fetch(QUOTE_URL, {cache: 'no-store'})).json(); }
  catch { document.querySelectorAll('[data-live]').forEach(el => el.textContent = '即時報價取得失敗，顯示排程更新時的價格'); return; }
  document.querySelectorAll('[data-q]').forEach(el => {
    const q = d[el.dataset.q]; if (!q) return;
    const p = el.querySelector('.p'), text = money(el.dataset.c, q.price);
    if (p.textContent !== text && el.classList.contains('price-big')) {
      p.classList.remove('flash'); void p.offsetWidth; p.classList.add('flash');
    }
    p.textContent = text;
    el.querySelector('.c').innerHTML = signed((q.price / q.prev - 1) * 100, 2);
  });
  document.querySelectorAll('[data-level]').forEach(el => {
    const q = d[el.dataset.of]; if (!q) return;
    const g = (el.dataset.level / q.price - 1) * 100;
    el.className = g > 0 ? 'up' : 'down'; el.textContent = `${g > 0 ? '+' : ''}${g.toFixed(1)}%`;
  });
  const tz = t => t.endsWith('.TW') || t === '^TWII' ? 'Asia/Taipei' : 'America/New_York';
  document.querySelectorAll('.chart').forEach(el => {
    const q = d[el.dataset.of];
    if (q && el.setLast) el.setLast(q.price, new Date(q.time).toLocaleDateString('sv-SE', {timeZone: tz(el.dataset.of)}));
  });
  document.querySelectorAll('[data-live]').forEach(el => {
    const q = d[el.dataset.live]; if (!q) return;
    const t = new Date(q.time).toLocaleString('zh-TW', {timeZone: 'Asia/Taipei', hour12: false, month: 'numeric', day: 'numeric', hour: '2-digit', minute: '2-digit', second: '2-digit'});
    el.textContent = `即時報價 ${t}（台灣時間）・來源 ${q.source === 'twse' ? '證交所' : 'Yahoo'}${q.source === 'yahoo' && el.dataset.live !== 'QQQ' ? '（證交所暫時連不上，可能延遲）' : ''}・每 30 秒更新`;
  });
}
live();
setInterval(() => { if (!document.hidden) live(); }, 30000);
document.addEventListener('visibilitychange', () => { if (!document.hidden) live(); });
"""


def render_page():
    items = [i for group in ALL_TARGETS.values() for i in group]
    by_ticker = {i["ticker"]: i for i in items}
    cards = "".join(render_market(i, by_ticker) for i in items if "trade" in i)
    updated = datetime.now(timezone(timedelta(hours=8))).strftime("%Y-%m-%d %H:%M")
    page = f"""<!doctype html>
<html lang="zh-Hant"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Stock Notify 現況</title>
<style>{PAGE_CSS}</style></head><body>
<header><h1>Stock Notify 現況</h1><p class="muted">更新於 {updated}（台灣時間），均線與部位於每次檢查後更新，報價與距離即時更新・200MA 為連續 3 天確認</p></header>
<main>{cards}</main>
<script>{PAGE_JS}</script>
</body></html>"""
    os.makedirs("_site", exist_ok=True)
    with open("_site/index.html", "w", encoding="utf-8") as f:
        f.write(page)


def main():
    # 支援命令列參數: us, tw, all, page (預設 all)
    market = sys.argv[1] if len(sys.argv) > 1 else "all"

    if market == "page":
        render_page()
        return

    if market == "all":
        watchlist = [item for group in ALL_TARGETS.values() for item in group]
    elif market in ALL_TARGETS:
        watchlist = ALL_TARGETS[market]
    else:
        print(f"未知市場: {market}，可用: {', '.join(ALL_TARGETS.keys())}, all")
        sys.exit(1)
    # 0050/00631L/TQQQ 只供現況頁報價，訊號只看策略指標
    watchlist = [item for item in watchlist if "trade" in item]

    for item in watchlist:
        ticker = item["ticker"]
        name = item["name"]
        currency = item["currency"]

        print(f"\n{'='*50}")
        print(f"  檢查 {name} ({ticker})")
        print(f"{'='*50}")

        status = get_status(ticker, name, item.get("early", False))

        print(f"  日期: {status['date']}")
        print(f"  收盤: {currency}{status['close']:.2f}")
        print(f"  200MA: {currency}{status['ma200']:.2f}")
        print(f"  差距: {status['diff_pct']:+.2f}%")
        print(f"  位於 200MA {'上方' if status['above'] else '下方'}")
        print(f"  連續 {status['streak']} 天在{'上方' if status['above'] else '下方'}")
        if status['ma504'] is not None:
            diff_504 = (status['close'] / status['ma504'] - 1) * 100
            print(f"  2年線(504MA): {currency}{status['ma504']:.2f} ({diff_504:+.2f}%)")
        if status['ma756'] is not None:
            diff_756 = (status['close'] / status['ma756'] - 1) * 100
            print(f"  3年線(756MA): {currency}{status['ma756']:.2f} ({diff_756:+.2f}%)")

        alerts = check_alerts(status, currency, item.get("layered", False))

        if not alerts:
            print("  無需通知，目前無觸發條件。")
            continue

        side = "上方" if status["above"] else "下方"
        last3 = "\n".join(f"  {d}  {currency}{c:,.2f}（距 200MA {(c / m - 1) * 100:+.2f}%）"
                           for d, c, m in status["last3"])
        parts = []
        for alert in alerts:
            print(f"  觸發通知: {alert['title']}")
            extra = alert.get("extra_rows", "")
            parts.append(f"*{alert['title']}*\n{alert['event']}\n" + (f"{extra}\n" if extra else "")
                         + f"👉 {alert['action']}")
        slack_dm("\n\n".join(parts) + f"""

{name} 收盤 {currency}{status['close']:,.2f}・200MA {currency}{status['ma200']:,.2f}（{status['diff_pct']:+.2f}%）・連續 {status['streak']} 天在{side}
近三日：
{last3}
<https://ryuichl.github.io/stock-notify/|現況頁>""")

if __name__ == "__main__":
    main()
