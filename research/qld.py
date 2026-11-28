import sys, os
sys.path.insert(0, os.path.dirname(__file__))
import pandas as pd
import strategies as S
from split import split_on_sell
from summary import big_table


def quarterly_blend(ru, rl, w_lev, cost):
    """原型與槓桿固定比例，每季第一個交易日再平衡"""
    q = ru.index.to_period("Q")
    hl, hu = w_lev, 1 - w_lev
    out = []
    for i in range(len(ru)):
        hl *= 1 + rl.iat[i]; hu *= 1 + ru.iat[i]
        if i > 0 and q[i] != q[i - 1]:
            v = hl + hu
            v -= abs(hl - v * w_lev) * cost
            hl, hu = v * w_lev, v * (1 - w_lev)
        out.append(hl + hu)
    return pd.Series(out, index=ru.index)


def curves():
    sig, u, cash, borrow, actual = S.market("us")
    st = S.stages(sig)
    idx = st.index.intersection(u.index)
    cost = 0.0005
    ru, rc = u.reindex(idx).fillna(0), cash.reindex(idx).fillna(0)
    r2 = S.lev_returns(u, borrow, 2, actual).reindex(idx).fillna(0)
    r3 = S.lev_returns(u, borrow, 3, actual).reindex(idx).fillna(0)
    args = (r2, ru, rc, cost)
    hold = lambda r: (1 + r).cumprod()
    return {
        "QQQ 持有": hold(ru),
        "QLD 持有": hold(r2),
        "TQQQ 持有": hold(r3),
        "QQQ＋QLD 各半（約 1.5 倍）": quarterly_blend(ru, r2, 0.5, cost),
        "跌破換現金（QLD）": S.simulate(st, S.STRATS["A 只做 200MA"], *args),
        "分層抄底（QLD）": S.simulate(st, S.STRATS["B 現行(分層槓桿50/50)"], *args),
        "跌破換原型（QLD）": S.simulate(st, S.STRATS["G 跌破200MA改抱1x"], *args),
        "各半混合（QLD）": split_on_sell(st, *args),
    }


if __name__ == "__main__":
    big_table("美股：QQQ 訊號，策略用 QLD（2 倍）", curves(),
              "長期 2000~", "實際 QLD 2006~", "2006-06-22",
              [2000, 2003, 2005, 2008, 2010, 2013, 2016, 2020, 2022, 2024])
