import sys, os
sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import pandas as pd
from data import closes, tw50_total_return, us_cash_rate
from check_ma200 import signal_masks
from baseline import xirr

SPREAD = 0.0075        # 槓桿 ETF 借貸成本高於國庫券的部分（以 TQQQ/QLD 校準）
TW_BORROW = 0.02       # 00631L 借貸成本（以 00631L 校準）
TW_CASH = 0.01         # 台幣閒置資金利率
TW_DIV = 0.03          # 2009 年前以大盤價格 + 3%/年 估含息報酬（2009~ 實測差 3.04%）


def market(name):
    if name == "us":
        sig = closes("QQQ")
        u = sig.pct_change().dropna()
        cash = us_cash_rate().reindex(u.index).ffill().fillna(0)
        borrow = cash + SPREAD / 252
        actual = {3: ("TQQQ", 0.0095), 2: ("QLD", 0.0095)}
    else:
        sig = closes("^TWII")
        twii_r = sig.pct_change().dropna()
        tw50, _ = tw50_total_return()
        tr = tw50.pct_change().dropna()
        u = (twii_r + TW_DIV / 252).where(twii_r.index < tr.index[0], tr.reindex(twii_r.index))
        u = u.fillna(twii_r)
        cash = pd.Series(TW_CASH / 252, index=u.index)
        borrow = pd.Series(TW_BORROW / 252, index=u.index)
        actual = {2: ("00631L.TW", 0.01)}
    return sig, u, cash, borrow, actual


def lev_returns(u, borrow, lev, actual, use_actual=True):
    fee = actual.get(lev, (None, 0.0095))[1]
    syn = lev * u - (lev - 1) * borrow - fee / 252
    if use_actual and lev in actual:
        t = actual[lev][0]
        start = "2016-01-04" if t == "00631L.TW" else None
        a = closes(t).pct_change().dropna()
        a = a[start:] if start else a.iloc[1:]
        syn = syn.where(syn.index < a.index[0], a.reindex(syn.index))
        syn = syn.fillna(lev * u)
    return syn


def stages(sig):
    df = pd.DataFrame({"Close": sig})
    for n in (200, 504, 756):
        df[f"MA{n}"] = sig.rolling(n).mean()
    df = df.dropna(subset=["MA200"])
    df["above"] = df.Close > df.MA200
    m = signal_masks(df)
    st = pd.Series(pd.NA, index=df.index, dtype="object")
    st[m["站上 200MA"]] = "in"
    st[m["跌破 200MA"]] = "out"
    st[m["跌破 2 年線"]] = "l1"
    st[m["跌破 3 年線"]] = "l2"
    st.iloc[0] = "in" if df.above.iloc[0] else "out"
    return st.ffill()


# (槓桿, 1x, 現金)
STRATS = {
    "原型買進持有":           {"in": (0, 1, 0), "out": (0, 1, 0), "l1": (0, 1, 0), "l2": (0, 1, 0)},
    "槓桿買進持有":           {"in": (1, 0, 0), "out": (1, 0, 0), "l1": (1, 0, 0), "l2": (1, 0, 0)},
    "A 只做 200MA":           {"in": (1, 0, 0), "out": (0, 0, 1), "l1": (0, 0, 1), "l2": (0, 0, 1)},
    "B 現行(分層槓桿50/50)":  {"in": (1, 0, 0), "out": (0, 0, 1), "l1": (.5, 0, .5), "l2": (1, 0, 0)},
    "C 分層改 1x":            {"in": (1, 0, 0), "out": (0, 0, 1), "l1": (0, .5, .5), "l2": (0, 1, 0)},
    "D 2年線1x/3年線槓桿":    {"in": (1, 0, 0), "out": (0, 0, 1), "l1": (0, .5, .5), "l2": (.5, .5, 0)},
    "E 分層槓桿33/67":        {"in": (1, 0, 0), "out": (0, 0, 1), "l1": (1/3, 0, 2/3), "l2": (1, 0, 0)},
    "F 只用3年線(槓桿)":      {"in": (1, 0, 0), "out": (0, 0, 1), "l1": (0, 0, 1), "l2": (1, 0, 0)},
    "G 跌破200MA改抱1x":      {"in": (1, 0, 0), "out": (0, 1, 0), "l1": (0, 1, 0), "l2": (0, 1, 0)},
    "H 50%原型+50%現行B":     "blend",
}


def simulate(stage, w_map, rl, ru, rc, cost, monthly_rebal=False, lag=1):
    """持有部位隨報酬漂移；階段變動或每月時再平衡，扣換手成本。lag=1：訊號日隔天收盤成交"""
    idx = rl.index
    target = stage.reindex(idx).ffill().shift(lag).bfill().map(lambda s: w_map[s])
    month = idx.to_period("M")
    h = list(target.iloc[0]); eq = []
    prev_t = target.iloc[0]
    for i, d in enumerate(idx):
        h = [h[0] * (1 + rl.iat[i]), h[1] * (1 + ru.iat[i]), h[2] * (1 + rc.iat[i])]
        v = sum(h)
        t = target.iat[i]
        if t != prev_t or (monthly_rebal and i > 0 and month[i] != month[i - 1]):
            new = [v * w for w in t]
            turnover = sum(abs(a - b) for a, b in zip(new, h)) / 2
            v -= turnover * cost
            h = [v * w for w in t]
            prev_t = t
        eq.append(v)
    return pd.Series(eq, index=idx)


def curves(mkt, lev):
    sig, u, cash, borrow, actual = market(mkt)
    rl = lev_returns(u, borrow, lev, actual)
    st = stages(sig)
    idx = st.index.intersection(u.index)
    rl, ru, rc = rl.reindex(idx).fillna(0), u.reindex(idx).fillna(0), cash.reindex(idx).fillna(0)
    cost = 0.003 if mkt == "tw" else 0.0005
    out = {}
    for name, w in STRATS.items():
        if w == "blend":
            b = STRATS["B 現行(分層槓桿50/50)"]
            w = {k: tuple(.5 * x + .5 * y for x, y in zip(v, (0, 1, 0))) for k, v in b.items()}
            out[name] = simulate(st, w, rl, ru, rc, cost, monthly_rebal=True)
        else:
            out[name] = simulate(st, w, rl, ru, rc, cost)
    return out


def dca_irr(eq):
    buy = eq.groupby(eq.index.to_period("M")).head(1).index
    units = (1 / eq[buy]).sum()
    flows = [(d, -1.0) for d in buy] + [(eq.index[-1], float(units * eq.iloc[-1]))]
    return xirr(flows)


def window_stats(eq, years):
    starts = eq.groupby(eq.index.to_period("M")).head(1).index
    L, D = [], []
    for s in starts:
        e = s + pd.DateOffset(years=years)
        if e > eq.index[-1]: break
        w = eq[s:e]
        L.append((w.iloc[-1] / w.iloc[0]) ** (1 / years) - 1)
        D.append(dca_irr(w))
    return pd.Series(L), pd.Series(D)


def p(x): return f"{x*100:5.1f}%"


def table(title, cs, start=None):
    print(f"\n### {title}")
    print("| 策略 | 全期 CAGR | 全期定額 IRR | 10年單筆 P10/中位 | 10年定額 P10/中位 | 20年單筆 P10/中位 | 20年定額 P10/中位 | 最大回撤 |")
    print("|---|---|---|---|---|---|---|---|")
    for name, eq in cs.items():
        if start: eq = eq[start:]
        eq = eq / eq.iloc[0]
        yrs = (eq.index[-1] - eq.index[0]).days / 365.25
        cg = eq.iloc[-1] ** (1 / yrs) - 1
        cells = [name, p(cg), p(dca_irr(eq))]
        for y in (10, 20):
            l, d = window_stats(eq, y)
            if len(l) < 3:
                cells += ["—", "—"]
            else:
                cells += [f"{p(l.quantile(.1))} / {p(l.median())}", f"{p(d.quantile(.1))} / {p(d.median())}"]
        cells.append(p((eq / eq.cummax() - 1).min()))
        print("| " + " | ".join(cells) + " |")


if __name__ == "__main__":
    us3 = curves("us", 3)
    table(f"美股 QQQ / 3x（{us3['原型買進持有'].index[0]:%Y}~，2010 前合成）", us3)
    table("美股 QQQ / 3x（實際 TQQQ 2010~）", us3, "2010-02-12")
    us2 = curves("us", 2)
    table(f"美股 QQQ / 2x（{us2['原型買進持有'].index[0]:%Y}~，2006 前合成）", us2)
    tw2 = curves("tw", 2)
    table(f"台股 0050 / 2x（{tw2['原型買進持有'].index[0]:%Y}~，2016 前合成）", tw2)
    table("台股 0050 / 2x（實際 00631L 2016~）", tw2, "2016-01-04")
