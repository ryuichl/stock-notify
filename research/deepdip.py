import sys, os
sys.path.insert(0, os.path.dirname(__file__))
import pandas as pd
import strategies as S
from split import split_on_sell
from summary import big_table
from reentry import confirmed, simulate_weights

YEARS = [2000, 2003, 2005, 2008, 2010, 2013, 2016, 2020, 2022, 2024]


def run(mkt):
    sig, u, cash, borrow, actual = S.market(mkt)
    st = S.stages(sig)
    idx = st.index.intersection(u.index)
    cost = 0.003 if mkt == "tw" else 0.0005
    lev = 3 if mkt == "us" else 2
    ru, rc = u.reindex(idx).fillna(0), cash.reindex(idx).fillna(0)
    rl = S.lev_returns(u, borrow, lev, actual).reindex(idx).fillna(0)
    rets = pd.DataFrame({"lev": rl, "one": ru})
    args = (rl, ru, rc, cost)

    px = sig.reindex(idx)
    stage = st.reindex(idx).ffill()
    below = stage != "in"
    rnd = (below != below.shift()).cumsum()
    dd = (sig / sig.cummax() - 1).reindex(idx)
    deepest = dd.groupby(rnd).cummin()

    def ladder(levels):
        """跌破 200MA 期間，原型從歷史高點的跌幅每到一個門檻，就把 1/3 原型換成槓桿（同一輪只增不減）"""
        crossed = sum((deepest <= t).astype(float) for t in levels) / len(levels)
        w_lev = crossed.where(below, 1.0)
        return simulate_weights(pd.DataFrame({"lev": w_lev, "one": 1 - w_lev}), rets, cost)

    ma50 = sig.rolling(50).mean().reindex(idx)
    vol20 = sig.pct_change().rolling(20).std().reindex(idx) * 252 ** 0.5
    calm_up = confirmed(((vol20 < 0.25) & (px > ma50)).fillna(False))
    on5a = (~below) | (below & calm_up)
    eq5a = simulate_weights(pd.DataFrame({"lev": on5a.astype(float), "one": (~on5a).astype(float)}), rets, cost)

    name = "TQQQ" if mkt == "us" else "00631L"
    one = "QQQ" if mkt == "us" else "0050"
    hold = lambda r: (1 + r).cumprod()
    return {
        f"{one} 持有": hold(ru),
        f"{name} 持有": hold(rl),
        "分層抄底（現行）": S.simulate(st, S.STRATS["B 現行(分層槓桿50/50)"], *args),
        "跌破換原型": S.simulate(st, S.STRATS["G 跌破200MA改抱1x"], *args),
        "5A 提前買回": eq5a,
        "深跌分批 −30/−45/−60%": ladder([-0.30, -0.45, -0.60]),
        "深跌分批 −40/−55/−70%": ladder([-0.40, -0.55, -0.70]),
    }


if __name__ == "__main__":
    big_table("美股：QQQ 訊號，槓桿用 TQQQ", run("us"), "長期 2000~", "實際 TQQQ 2010~", "2010-02-12", YEARS)
    big_table("台股：大盤訊號，槓桿用 00631L", run("tw"), "長期 1998~", "實際 00631L 2016~", "2016-01-04", YEARS)
