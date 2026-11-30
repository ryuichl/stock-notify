// 現況頁即時報價：證交所與 Yahoo 都沒開 CORS，由這裡代抓。只回固定清單，不當通用 proxy
const TW = { "^TWII": "t00", "0050.TW": "0050", "00631L.TW": "00631L" };
const US = ["QQQ", "TQQQ"];
const UA = { "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/140.0 Safari/537.36" };
// 證交所 MIS 從 Cloudflare 打過去常回 520（MIS 本身也在 Cloudflare 後面），失敗就改用 Yahoo（source 標示來源）

async function twseOnce() {
  const ex = Object.values(TW).map(c => `tse_${c}.tw`).join("|");
  const r = await fetch(`https://mis.twse.com.tw/stock/api/getStockInfo.jsp?ex_ch=${encodeURIComponent(ex)}&json=1&delay=0`,
    { headers: { ...UA, Referer: "https://mis.twse.com.tw/stock/index.jsp", Accept: "application/json" } });
  const text = await r.text();
  if (!r.ok) throw new Error(`TWSE ${r.status}`);
  const { msgArray = [], rtmessage } = JSON.parse(text);
  if (!msgArray.length) throw new Error(`TWSE 無資料: ${rtmessage}`);
  const out = {};
  for (const [t, code] of Object.entries(TW)) {
    const m = msgArray.find(x => x.c === code);
    if (!m) continue;
    let price = parseFloat(m.z);
    if (isNaN(price)) {
      // 兩筆成交之間 z 為 "-"，用最佳買賣價中間價
      const q = [m.b, m.a].map(s => parseFloat((s || "").split("_")[0])).filter(v => !isNaN(v));
      price = q.length ? q.reduce((a, b) => a + b) / q.length : NaN;
    }
    if (!isNaN(price)) out[t] = { price, prev: parseFloat(m.y), time: Number(m.tlong), source: "twse" };
  }
  return out;
}

async function twse() {
  try {
    return await twseOnce();
  } catch {
    return await twseOnce();
  }
}

async function yahoo(t) {
  const r = await fetch(`https://query1.finance.yahoo.com/v8/finance/chart/${t}?interval=1d&range=1d`, { headers: UA });
  const m = (await r.json()).chart.result[0].meta;
  return { price: m.regularMarketPrice, prev: m.chartPreviousClose, time: m.regularMarketTime * 1000, source: "yahoo" };
}

export default {
  async fetch() {
    const out = {};
    const errors = {};
    await Promise.allSettled([
      twse().then(q => Object.assign(out, q), async e => {
        errors.twse = String(e);
        await Promise.allSettled(Object.keys(TW).map(t => yahoo(t).then(q => { out[t] = q; })));
      }),
      ...US.map(t => yahoo(t).then(q => { out[t] = q; }, e => { errors[t] = String(e); })),
    ]);
    if (Object.keys(errors).length) out.errors = errors;
    return Response.json(out, {
      headers: { "Access-Control-Allow-Origin": "*", "Cache-Control": "public, max-age=15" },
    });
  },
};
