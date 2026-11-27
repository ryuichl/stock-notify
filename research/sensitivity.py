import sys, os
sys.path.insert(0, os.path.dirname(__file__))
import pandas as pd
import strategies as S


def confirmed_stage(sig, ma, days):
    """收盤連續 days 天在 MA 另一側才確認換邊；回傳 'in' / 'out'"""
    m = sig.rolling(ma).mean()
    above = (sig > m)[m.notna()]
    run = above.groupby((above != above.shift()).cumsum()).cumcount() + 1
    st = pd.Series(pd.NA, index=above.index, dtype="object")
    st[(run == days) & above] = "in"
    st[(run == days) & ~above] = "out"
    st.iloc[0] = "in" if above.iloc[0] else "out"
    return st.ffill()


def fast_curve(stage, w_map, rl, ru, rc, cost):
    idx = rl.index
    st = stage.reindex(idx).ffill().shift(2).bfill()
    w = st.map(w_map)
    r = sum(w.map(lambda t: t[k]) * x for k, x in enumerate((rl, ru, rc)))
    switch = (st != st.shift()).fillna(False)
    switch.iloc[0] = False
    return ((1 + r) * (1 - switch * cost)).cumprod()


def row(name, eq):
    eq = eq / eq.iloc[0]
    yrs = (eq.index[-1] - eq.index[0]).days / 365.25
    cells = [name, S.p(eq.iloc[-1] ** (1 / yrs) - 1), S.p(S.dca_irr(eq))]
    for y in (10, 20):
        l, d = S.window_stats(eq, y)
        cells += ["—", "—"] if len(l) < 3 else [f"{S.p(l.quantile(.1))} / {S.p(l.median())}", f"{S.p(d.quantile(.1))} / {S.p(d.median())}"]
    return "| " + " | ".join(cells) + " |"


HEAD = ("| 設定 | 全期 CAGR | 全期定額 IRR | 10年單筆 P10/中位 | 10年定額 P10/中位 | 20年單筆 P10/中位 | 20年定額 P10/中位 |\n"
        "|---|---|---|---|---|---|---|")

G = {"in": (1, 0, 0), "out": (0, 1, 0)}
HYBRIDS = {
    "G 跌破抱原型（基準）": {"in": (1, 0, 0), "out": (0, 1, 0), "l1": (0, 1, 0), "l2": (0, 1, 0)},
    "G1 G+2年線換半槓桿+3年線全槓桿": {"in": (1, 0, 0), "out": (0, 1, 0), "l1": (.5, .5, 0), "l2": (1, 0, 0)},
    "G2 G+只在3年線換全槓桿": {"in": (1, 0, 0), "out": (0, 1, 0), "l1": (0, 1, 0), "l2": (1, 0, 0)},
    "B 現行（對照）": S.STRATS["B 現行(分層槓桿50/50)"],
}


def run(mkt, lev, periods, div_drag=0.0):
    sig, u, cash, borrow, actual = S.market(mkt)
    rl = S.lev_returns(u, borrow, lev, actual)
    u_net = u - div_drag / 252
    cost = 0.003 if mkt == "tw" else 0.0005
    st_main = S.stages(sig)
    idx = st_main.index.intersection(u.index)
    rl, ru, rc = rl.reindex(idx).fillna(0), u_net.reindex(idx).fillna(0), cash.reindex(idx).fillna(0)

    for title, start in periods:
        print(f"\n#### 參數敏感度：{title}\n{HEAD}")
        for ma in (150, 200, 250):
            for days in (1, 3, 5):
                st = confirmed_stage(sig, ma, days)
                eq = fast_curve(st, G, rl, ru, rc, cost)
                eq = eq[start:] if start else eq
                n = int((st.reindex(eq.index) != st.reindex(eq.index).shift()).sum() - 1)
                print(row(f"MA{ma} / 確認 {days} 天（換手 {n} 次）", eq))
        print(f"\n#### 分層混合：{title}\n{HEAD}")
        for name, w in HYBRIDS.items():
            eq = S.simulate(st_main, w, rl, ru, rc, cost)
            print(row(name, eq[start:] if start else eq))


if __name__ == "__main__":
    print("### 美股 QQQ / 3x")
    run("us", 3, [("長期 2000~（2010 前合成）", None), ("實際 TQQQ 2010~", "2010-02-12")])
    print("\n### 台股 0050 / 2x")
    run("tw", 2, [("長期 1998~（2016 前合成）", None), ("實際 00631L 2016~", "2016-01-04")])
