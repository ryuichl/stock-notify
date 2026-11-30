"""
監控標的與均線的關係，在關鍵時刻建立 GitHub Issue 通知。

監控標的：QQQ、TQQQ、台股大盤加權指數(TAIEX)、0050、00631L
`python check_ma200.py page` 產生 _site/index.html 現況頁(GitHub Pages)
通知時機：
1. 跌破 200MA（第 1 天）
2. 連續 1~3 天低於 200MA
3. 漲回 200MA（第 1 天）
4. 連續 1~3 天高於 200MA
5. 跌破 2 年線 (504MA) — 金字塔買入訊號
6. 跌破 3 年線 (756MA) — 金字塔加碼訊號
7. QQQ 提前買回（5A）：跌破 200MA 期間「20 日波動 < 25% 且收盤 > 50MA」連續 3 天成立 / 不成立（見 research/README.md）
"""

import sys
import json
import html
import os
from datetime import datetime, timezone, timedelta
import subprocess
from functools import lru_cache
import yfinance as yf
import pandas as pd


# ── 監控清單 ──────────────────────────────────────────────
ALL_TARGETS = {
    "us": [
        {"ticker": "QQQ", "name": "QQQ", "currency": "$", "trade": "TQQQ", "early": True},
        {"ticker": "TQQQ", "name": "TQQQ", "currency": "$"},
    ],
    "tw": [
        {"ticker": "^TWII", "name": "台股大盤", "currency": "", "trade": "00631L.TW"},
        {"ticker": "0050.TW", "name": "0050", "currency": ""},
        {"ticker": "00631L.TW", "name": "00631L", "currency": ""},
    ],
}


def fill_recent(ticker, close):
    """Yahoo 日線最近幾天常是 NaN 或整列缺漏：用小時線補，最後一天用即時價(收盤後即收盤價)"""
    hourly = yf.download(ticker, period="5d", interval="1h", progress=False)["Close"].squeeze().dropna()
    recent = hourly.groupby(hourly.index.tz_localize(None).normalize()).last()
    recent.iloc[-1] = yf.Ticker(ticker).fast_info["lastPrice"]
    return close.dropna().combine_first(recent)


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


def last_signals(data, early=False):
    """歷史上每種操作訊號最近一次發生的日期，沒發生過為 None"""
    return [(label, mask[mask].index[-1] if mask.any() else None)
            for label, mask in signal_masks(data, early).items()]


def render_signals(data, trade_item, early=False):
    trade = load_history(trade_item["ticker"])["Close"]
    now = float(trade.iloc[-1])
    c = trade_item["currency"]
    rows = []
    for label, date in last_signals(data, early):
        price = trade.asof(date) if date is not None else None
        if price is None or pd.isna(price):
            rows.append(f"<tr><td>{label}</td><td>—</td><td>—</td><td>—</td></tr>")
        else:
            rows.append(
                f"<tr><td>{label}</td><td>{pd.Timestamp(date):%Y-%m-%d}</td>"
                f"<td>{c}{price:,.2f}</td><td>{pct(now, float(price))}</td></tr>"
            )
    name = html.escape(trade_item["name"])
    return (f"<h3>上次訊號（{name} 當時價）</h3><p class=\"muted note\">200MA 為連續 3 天確認</p>"
            f"<table><tr><th>訊號</th><th>日期</th><th>{name}</th><th>至今</th></tr>{''.join(rows)}</table>")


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


def issue_exists(title):
    result = subprocess.run(
        ["gh", "issue", "list", "--state", "all", "--limit", "500", "--json", "title", "--jq", ".[].title"],
        capture_output=True, text=True, encoding="utf-8",
    )
    return title in result.stdout.splitlines()


def close_old_issues(name, keep_titles):
    """同標的有新通知時，關閉之前還開著的 Issue"""
    result = subprocess.run(
        ["gh", "issue", "list", "--state", "open", "--limit", "500", "--json", "number,title"],
        capture_output=True, text=True, encoding="utf-8",
    )
    for issue in json.loads(result.stdout or "[]"):
        if f" {name} " in issue["title"] and issue["title"] not in keep_titles:
            subprocess.run(["gh", "issue", "close", str(issue["number"]), "--comment", "已有較新的通知，自動關閉"])
            print(f"  已關閉舊 Issue #{issue['number']}: {issue['title']}")


def create_issue(title, body):
    """用 gh CLI 建立 GitHub Issue，並指派給 repo owner 以觸發 email 通知"""
    if issue_exists(title):
        print(f"  已有相同 Issue，略過: {title}")
        return
    cmd = [
        "gh", "issue", "create",
        "--title", title,
        "--body", body,
        "--assignee", "ryuichl",
    ]
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode == 0:
        print(f"  Issue 已建立: {result.stdout.strip()}")
    else:
        print(f"  建立 Issue 失敗: {result.stderr}")


def check_alerts(status, currency):
    """根據狀態產生通知列表"""
    name = status["name"]
    alerts = []

    # 1. 今天跌破 200MA
    if status["yesterday_above"] and not status["above"]:
        alerts.append({
            "title": f"⚠️ {name} 跌破 200MA ({status['date']})",
            "emoji": "⚠️",
            "event": "跌破 200 日均線（第 1 天）",
            "action": "開始觀察，連續 3 天則確認趨勢轉換",
        })

    # 2. 連續 1~3 天低於 200MA
    if not status["above"] and 1 <= status["streak"] <= 3:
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
    if not status["yesterday_above"] and status["above"]:
        alerts.append({
            "title": f"📈 {name} 漲回 200MA ({status['date']})",
            "emoji": "📈",
            "event": "漲回 200 日均線（第 1 天）",
            "action": "開始觀察，連續 3 天則確認趨勢轉換",
        })

    # 4. 連續 1~3 天高於 200MA
    if status["above"] and 1 <= status["streak"] <= 3:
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
                "extra_rows": f"| 2 年線 (504MA) | {currency}{status['ma504']:.2f} |\n| 距 2 年線 | {diff_504:+.2f}% |",
            })
        elif not today_below_504 and yesterday_below_504:
            diff_504 = (status["close"] / status["ma504"] - 1) * 100
            alerts.append({
                "title": f"↩️ {name} 漲回 2 年線 504MA ({status['date']})",
                "emoji": "↩️",
                "event": f"漲回 2 年線 (504 日均線) 上方",
                "action": "價格已回到 2 年線上方",
                "extra_rows": f"| 2 年線 (504MA) | {currency}{status['ma504']:.2f} |\n| 距 2 年線 | {diff_504:+.2f}% |",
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
                "extra_rows": f"| 3 年線 (756MA) | {currency}{status['ma756']:.2f} |\n| 距 3 年線 | {diff_756:+.2f}% |",
            })
        elif not today_below_756 and yesterday_below_756:
            diff_756 = (status["close"] / status["ma756"] - 1) * 100
            alerts.append({
                "title": f"↩️ {name} 漲回 3 年線 756MA ({status['date']})",
                "emoji": "↩️",
                "event": f"漲回 3 年線 (756 日均線) 上方",
                "action": "價格已回到 3 年線上方",
                "extra_rows": f"| 3 年線 (756MA) | {currency}{status['ma756']:.2f} |\n| 距 3 年線 | {diff_756:+.2f}% |",
            })

    # 7. 提前買回（5A）
    early_rows = (f"| 50 日均線 | {currency}{status['ma50']:.2f} |\n"
                  f"| 20 日年化波動 | {status['vol20'] * 100:.1f}%（門檻 25%） |")
    if status["early_buy"]:
        alerts.append({
            "title": f"🚀 {name} 提前買回 ({status['date']})",
            "emoji": "🚀",
            "event": "跌破 200MA 期間，20 日波動 < 25% 且站上 50MA 連續 3 天",
            "action": "提前買回訊號！原型換回槓桿（若今天剛確認跌破 200MA，則續抱槓桿不換）",
            "extra_rows": early_rows,
        })
    if status["early_cancel"]:
        alerts.append({
            "title": f"↩️ {name} 取消提前買回 ({status['date']})",
            "emoji": "↩️",
            "event": "提前買回條件連續 3 天不成立",
            "action": "槓桿換回原型",
            "extra_rows": early_rows,
        })

    return alerts


def pct(close, ma):
    if ma is None:
        return '<span class="muted">資料不足</span>'
    d = (close / ma - 1) * 100
    return f'<span class="{"up" if d > 0 else "down"}">{d:+.2f}%</span>'


def render_page():
    items = [i for group in ALL_TARGETS.values() for i in group]
    by_ticker = {i["ticker"]: i for i in items}
    cards = []
    for item in items:
        early = item.get("early", False)
        s = get_status(item["ticker"], item["name"], early)
        c = item["currency"]
        side = "上方" if s["above"] else "下方"
        rows = "".join(
            f"<tr><td>{d}</td><td>{c}{cl:,.2f}</td><td>{pct(cl, m)}</td></tr>" for d, cl, m in s["last3"]
        )
        cards.append(f"""<section class="card">
<h2>{html.escape(s['name'])} <small>{html.escape(item['ticker'])}</small></h2>
<p class="price">{c}{s['close']:,.2f}</p>
<p class="muted">{s['date']}・連續 {s['streak']} 天在 200MA {side}</p>
<table>
<tr><th>200MA</th><td>{c}{s['ma200']:,.2f}</td><td>{pct(s['close'], s['ma200'])}</td></tr>
<tr><th>2 年線 504MA</th><td>{f"{c}{s['ma504']:,.2f}" if s['ma504'] else "—"}</td><td>{pct(s['close'], s['ma504'])}</td></tr>
<tr><th>3 年線 756MA</th><td>{f"{c}{s['ma756']:,.2f}" if s['ma756'] else "—"}</td><td>{pct(s['close'], s['ma756'])}</td></tr>
</table>
<h3>近三日</h3>
<table><tr><th>日期</th><th>收盤</th><th>距 200MA</th></tr>{rows}</table>
{render_signals(load_history(item["ticker"]), by_ticker[item["trade"]], early) if "trade" in item else ""}
</section>""")
    updated = datetime.now(timezone(timedelta(hours=8))).strftime("%Y-%m-%d %H:%M")
    page = f"""<!doctype html>
<html lang="zh-Hant"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Stock Notify 現況</title>
<style>
:root{{--bg:#f6f7f9;--fg:#1d2330;--card:#fff;--muted:#6b7280;--line:#e5e7eb;--up:#0f8a4b;--down:#c62828}}
@media (prefers-color-scheme:dark){{:root{{--bg:#111418;--fg:#e6e8eb;--card:#1b1f25;--muted:#9aa3ad;--line:#2c323a;--up:#4cc38a;--down:#ff6b6b}}}}
body{{margin:0;padding:16px;background:var(--bg);color:var(--fg);font-family:system-ui,sans-serif}}
main{{max-width:960px;margin:auto;display:grid;gap:16px;grid-template-columns:repeat(auto-fit,minmax(280px,1fr))}}
h1{{max-width:960px;margin:0 auto 4px;font-size:1.4rem}} header p{{max-width:960px;margin:0 auto 16px}}
.card{{background:var(--card);border:1px solid var(--line);border-radius:12px;padding:16px}}
h2{{margin:0;font-size:1.2rem}} h2 small{{color:var(--muted);font-weight:400;font-size:.8rem}} h3{{font-size:.9rem;margin:16px 0 4px}}
.price{{font-size:1.8rem;font-weight:600;margin:8px 0 0}} .muted{{color:var(--muted)}} .note{{font-size:.8rem;margin:0 0 4px}}
table{{width:100%;border-collapse:collapse;font-size:.9rem;font-variant-numeric:tabular-nums}}
th,td{{padding:4px 0 4px 8px;white-space:nowrap;border-bottom:1px solid var(--line);text-align:right}} th:first-child,td:first-child{{text-align:left;padding-left:0}} th{{font-weight:500;color:var(--muted)}}
.up{{color:var(--up)}} .down{{color:var(--down)}}
</style></head><body>
<header><h1>Stock Notify 現況</h1><p class="muted">更新於 {updated}（台灣時間），每次檢查後自動更新</p></header>
<main>{"".join(cards)}</main>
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

        alerts = check_alerts(status, currency)

        if not alerts:
            print("  無需通知，目前無觸發條件。")
            continue

        last3_rows = "\n".join(
            f"| {d} | {currency}{c:.2f} | {currency}{m:.2f} | {(c / m - 1) * 100:+.2f}% | {'上方' if c > m else '下方'} |"
            for d, c, m in status["last3"]
        )

        for alert in alerts:
            extra = alert.get("extra_rows", "")
            if extra:
                extra = "\n" + extra
            body = f"""## {alert['emoji']} {name} — {alert['event']}

| 項目 | 數值 |
|------|------|
| 日期 | {status['date']} |
| {name} 收盤價 | {currency}{status['close']:.2f} |
| 200 日均線 | {currency}{status['ma200']:.2f} |
| 差距 | {status['diff_pct']:+.2f}% |
| 連續天數 | {status['streak']} 天在{'上方' if status['above'] else '下方'} |{extra}

### 近三日
| 日期 | 收盤 | 200MA | 差距 | 位置 |
|------|------|------|------|------|
{last3_rows}

### 建議動作
{alert['action']}

---
*此通知由 GitHub Actions 自動產生*
"""
            print(f"  觸發通知: {alert['title']}")
            create_issue(alert["title"], body)

        close_old_issues(name, [a["title"] for a in alerts])


if __name__ == "__main__":
    main()
