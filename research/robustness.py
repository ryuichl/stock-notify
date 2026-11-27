import sys, os
sys.path.insert(0, os.path.dirname(__file__))
import strategies as S
from sensitivity import row, HEAD

PICK = ["A 只做 200MA", "B 現行(分層槓桿50/50)", "G 跌破200MA改抱1x"]


def run(mkt, lev, periods):
    sig, u, cash, borrow, actual = S.market(mkt)
    rl0 = S.lev_returns(u, borrow, lev, actual)
    st = S.stages(sig)
    idx = st.index.intersection(u.index)
    cost = 0.003 if mkt == "tw" else 0.0005
    rl, rc = rl0.reindex(idx).fillna(0), cash.reindex(idx).fillna(0)
    for title, start in periods:
        print(f"\n#### 成交延遲：{title}\n{HEAD}")
        for name in PICK:
            for lag, lab in ((1, "隔天收盤"), (2, "再晚一天")):
                eq = S.simulate(st, S.STRATS[name], rl, u.reindex(idx).fillna(0), rc, cost, lag=lag)
                print(row(f"{name}｜{lab}", eq[start:] if start else eq))
        if mkt == "us":
            print(f"\n#### 美股配息預扣 30%（原型年化扣 0.2%）：{title}\n{HEAD}")
            for name in ["原型買進持有"] + PICK:
                eq = S.simulate(st, S.STRATS[name], rl, (u - 0.002 / 252).reindex(idx).fillna(0), rc, cost)
                print(row(f"{name}｜扣稅", eq[start:] if start else eq))


if __name__ == "__main__":
    print("### 美股 QQQ / 3x")
    run("us", 3, [("長期 2000~", None), ("實際 TQQQ 2010~", "2010-02-12")])
    print("\n### 台股 0050 / 2x")
    run("tw", 2, [("長期 1998~", None), ("實際 00631L 2016~", "2016-01-04")])
