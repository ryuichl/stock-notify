import sys, os
sys.path.insert(0, os.path.dirname(__file__))
import pandas as pd
import strategies as S
from reentry import confirmed


def episodes(mkt):
    sig, u, cash, borrow, actual = S.market(mkt)
    st = S.stages(sig)
    idx = st.index.intersection(u.index)
    lev = 3 if mkt == "us" else 2
    rl = S.lev_returns(u, borrow, lev, actual).reindex(idx).fillna(0)
    ru = u.reindex(idx).fillna(0)
    px = sig.reindex(idx)
    ma50 = sig.rolling(50).mean().reindex(idx)
    vol20 = sig.pct_change().rolling(20).std().reindex(idx) * 252 ** 0.5
    stage = st.reindex(idx).ffill()
    below = stage != "in"
    rules = {"4A": confirmed((px > ma50).fillna(False)),
             "5A": confirmed(((vol20 < 0.25) & (px > ma50)).fillna(False))}
    for name, cond in rules.items():
        on = (below & cond).shift(1).fillna(False)  # 隔天收盤成交後開始承擔報酬
        grp = (on != on.shift()).cumsum()
        rows = []
        for _, g in on[on].groupby(grp[on]):
            s, e = g.index[0], g.index[-1]
            nxt = idx[min(idx.get_loc(e) + 1, len(idx) - 1)]
            ended = "200MA 確認，續抱槓桿" if (stage[s:nxt] == "in").any() else "條件消失，換回原型"
            if e == idx[-1]: ended = "持有中"
            gl = (1 + rl[s:e]).prod() - 1
            gu = (1 + ru[s:e]).prod() - 1
            rows.append((s, e, len(g), ended, gl, gu))
        df = pd.DataFrame(rows, columns=["start", "end", "days", "ended", "lev", "one"])
        df["diff"] = (1 + df.lev) / (1 + df.one) - 1
        fake = df[df.ended == "條件消失，換回原型"]
        real = df[df.ended == "200MA 確認，續抱槓桿"]
        print(f"\n#### {mkt.upper()} {name}：提前買回 {len(df)} 次，被騙（條件消失換回原型）{len(fake)} 次、成功銜接 200MA {len(real)} 次")
        print(f"- 被騙那幾次：槓桿相對原型 平均 {fake['diff'].mean()*100:+.1f}%、最差 {fake['diff'].min()*100:+.1f}%、合計 {((1+fake['diff']).prod()-1)*100:+.1f}%")
        print(f"- 成功那幾次：槓桿相對原型 平均 {real['diff'].mean()*100:+.1f}%、合計 {((1+real['diff']).prod()-1)*100:+.1f}%")
        print("| 期間 | 天數 | 結束原因 | 槓桿 | 原型 | 相對原型 |\n|---|---|---|---|---|---|")
        for r in df.itertuples():
            if r.start.year in (2000, 2001, 2002, 2008, 2009, 2022, 2025, 2026):
                print(f"| {r.start:%Y-%m-%d} ~ {r.end:%Y-%m-%d} | {r.days} | {r.ended} | {r.lev*100:+.1f}% | {r.one*100:+.1f}% | {r.diff*100:+.1f}% |")


if __name__ == "__main__":
    episodes("us")
    episodes("tw")
