import sys, os
sys.path.insert(0, os.path.dirname(__file__))
import pandas as pd
import strategies as S
from split import split_on_sell
from summary import big_table

YEARS = [2000, 2003, 2005, 2008, 2010, 2013, 2016, 2020, 2022, 2024]


def confirmed(cond, days=3):
    """條件連續 days 天成立才轉 True、連續 days 天不成立才轉 False"""
    run = cond.groupby((cond != cond.shift()).cumsum()).cumcount() + 1
    st = pd.Series(pd.NA, index=cond.index, dtype="object")
    st[(run == days) & cond] = True
    st[(run == days) & ~cond] = False
    st.iloc[0] = bool(cond.iloc[0])
    return st.ffill().astype(bool)


def simulate_weights(target, rets, cost, lag=1):
    """target: 每日目標權重 DataFrame（欄位同 rets）；換目標時再平衡，其餘時間漂移"""
    target = target.shift(lag).bfill()
    cols = list(rets.columns)
    h = target.iloc[0].to_numpy(dtype=float)
    prev = tuple(h)
    R = rets.to_numpy(); T = target.to_numpy(dtype=float)
    out = []
    for i in range(len(rets)):
        h = h * (1 + R[i])
        v = h.sum()
        t = tuple(T[i])
        if t != prev:
            new = v * T[i]
            v -= abs(new - h).sum() / 2 * cost
            h = v * T[i]
            prev = t
        out.append(h.sum())
    return pd.Series(out, index=rets.index)


def run(mkt):
    sig, u, cash, borrow, actual = S.market(mkt)
    st = S.stages(sig)
    idx = st.index.intersection(u.index)
    cost = 0.003 if mkt == "tw" else 0.0005
    lev = 3 if mkt == "us" else 2
    ru, rc = u.reindex(idx).fillna(0), cash.reindex(idx).fillna(0)
    rl = S.lev_returns(u, borrow, lev, actual).reindex(idx).fillna(0)
    r2 = S.lev_returns(u, borrow, 2, actual).reindex(idx).fillna(0)
    rets = pd.DataFrame({"lev": rl, "lev2": r2, "one": ru, "cash": rc})
    args = (rl, ru, rc, cost)

    px = sig.reindex(idx)
    ma50 = sig.rolling(50).mean().reindex(idx)
    vol20 = sig.pct_change().rolling(20).std().reindex(idx) * 252 ** 0.5
    above50 = confirmed((px > ma50).fillna(False))
    calm_up = confirmed(((vol20 < 0.25) & (px > ma50)).fillna(False))
    stage = st.reindex(idx).ffill()
    below = stage != "in"

    def w(lev=0.0, lev2=0.0, one=0.0, cash=0.0):
        return pd.DataFrame({"lev": lev, "lev2": lev2, "one": one, "cash": cash}, index=idx, dtype=float)

    def early(cond):
        on = (~below) | (below & cond)
        return w(lev=on.astype(float), one=(~on).astype(float))

    t2 = w(lev=(stage == "in").astype(float),
           lev2=(stage == "l1") * 0.5 + (stage == "l2") * 1.0,
           one=(stage == "out") * 1.0 + (stage == "l1") * 0.5)

    name = "TQQQ" if mkt == "us" else "00631L"
    two = "QLD" if mkt == "us" else "00631L"
    hold = lambda r: (1 + r).cumprod()
    return {
        ("QQQ 持有" if mkt == "us" else "0050 持有"): hold(ru),
        f"{name} 持有": hold(rl),
        "分層抄底（現行）": S.simulate(st, S.STRATS["B 現行(分層槓桿50/50)"], *args),
        "各半混合": split_on_sell(st, *args),
        "跌破換原型": S.simulate(st, S.STRATS["G 跌破200MA改抱1x"], *args),
        "5A 跌破換原型＋波動降低且站上50MA提前買回": simulate_weights(early(calm_up), rets, cost),
        "4A 跌破換原型＋站上50MA提前買回": simulate_weights(early(above50), rets, cost),
        f"2A 跌破換原型＋2/3年線換{two}": simulate_weights(t2, rets, cost),
    }


if __name__ == "__main__":
    big_table("美股：QQQ 訊號，槓桿用 TQQQ", run("us"), "長期 2000~", "實際 TQQQ 2010~", "2010-02-12", YEARS)
    big_table("台股：大盤訊號，槓桿用 00631L", run("tw"), "長期 1998~", "實際 00631L 2016~", "2016-01-04", YEARS)
