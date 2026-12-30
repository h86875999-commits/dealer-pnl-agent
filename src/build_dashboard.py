"""
Step 4: 生成自包含 HTML 展示页（门店热力图 + 三级拆解瀑布图 + 情景测算 + 报告）
内置国家筛选交互，无外部依赖，可直接打开或部署为作品集 Demo 首页。
"""

from __future__ import annotations

import html
import json
from pathlib import Path

import markdown
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
METRIC_LABEL = {
    "new_car_rev": "新车收入", "new_car_gm_pct": "新车毛利率", "service_visits": "售后台次",
    "service_gp": "售后毛利", "derivative_gp": "衍生毛利", "total_exp": "门店总费用", "op_profit": "营业利润",
}


def store_heatmap(result: dict) -> str:
    pnl = pd.read_csv(ROOT / "data/raw/store_monthly_pnl.csv")
    sb = {(r["month"], r["store_id"]): r for r in result["scoreboard"]}
    top = {(r["month"], r["store_id"]) for r in result["detection"]["top5"]}
    stores = pnl[["store_id", "store_name", "country_name", "is_focus_loss"]].drop_duplicates("store_id").to_dict("records")
    months = sorted(pnl.month.unique())
    cell_w, cell_h, label_w = 25, 25, 152
    w = label_w + len(months) * cell_w + 12
    h = 30 + len(stores) * cell_h + 8
    parts = [f'<svg viewBox="0 0 {w} {h}" class="chart" role="img" aria-label="门店异常热力图">']
    for j, m in enumerate(months):
        parts.append(f'<text x="{label_w + j*cell_w + cell_w/2:.1f}" y="18" text-anchor="middle" class="axis">{m[2:]}</text>')
    for i, st in enumerate(stores):
        y = 30 + i * cell_h
        tag = " · 亏损" if st["is_focus_loss"] else ""
        parts.append(f'<text x="{label_w - 8}" y="{y + 16}" text-anchor="end" class="rowlab">{html.escape(st["country_name"] + " " + st["store_name"] + tag)}</text>')
        for j, m in enumerate(months):
            r = sb.get((m, st["store_id"]), {})
            score = r.get("score", 0)
            is_anom = r.get("is_anomaly", False)
            intensity = min(max(score - 45, 0) / 55.0, 1.0) if is_anom else 0.0
            color = f"rgba(234, 88, 12, {0.08 + 0.85*intensity:.2f})" if is_anom else "rgba(148, 163, 184, 0.08)"
            x = label_w + j * cell_w
            stroke = ' stroke="#0f172a" stroke-width="2"' if (m, st["store_id"]) in top else ""
            parts.append(f'<rect x="{x}" y="{y+2}" width="{cell_w-3}" height="{cell_h-4}" rx="3" fill="{color}"{stroke} '
                         f'data-country="{st["country_name"]}"/>')
            if (m, st["store_id"]) in top:
                parts.append(f'<text x="{x + cell_w/2 - 1.5:.1f}" y="{y + 17}" text-anchor="middle" class="hot">!</text>')
    parts.append("</svg>")
    return "".join(parts)


def bridge_chart(at: dict) -> str:
    """营业利润桥：毛利变动 + 五项费用影响 → 营业利润变动（万元）"""
    items = [("毛利变动", at["gp_change_wan"])] + [(f["name"], f["amount_wan"]) for f in at["exp_factors"]]
    vals = [0.0]
    cum = 0.0
    for _, v in items:
        cum += v
        vals.append(cum)
    lo, hi = min(vals + [at["op_change_wan"]]), max(vals + [at["op_change_wan"]])
    span = max(hi - lo, 5.0)
    lo, hi = lo - span * 0.2, hi + span * 0.2
    W, H = 680, 300
    left, top, plot_w, plot_h = 56, 20, 600, 220
    y = lambda v: top + plot_h * (hi - v) / (hi - lo)
    parts = [f'<svg viewBox="0 0 {W} {H}" class="chart" role="img" aria-label="营业利润桥">']
    for k in range(5):
        v = lo + (hi - lo) * k / 4
        yy = y(v)
        parts.append(f'<line x1="{left}" y1="{yy:.1f}" x2="{left+plot_w}" y2="{yy:.1f}" stroke="var(--border)" stroke-dasharray="3 4"/>')
        parts.append(f'<text x="{left-6}" y="{yy+4:.1f}" text-anchor="end" class="axis">{v:.0f}</text>')
    bars = [("起点", 0.0, 0.0, None, "base")]
    cum = 0.0
    for label, v in items:
        bars.append((label, cum, cum + v, v, "pos" if v >= 0 else "neg"))
        cum += v
    bars.append(("营业利润变动", at["op_change_wan"], at["op_change_wan"], None, "base"))
    n = len(bars)
    step, bw = plot_w / n, plot_w / n * 0.66
    for i, (label, a, b, d, kind) in enumerate(bars):
        x = left + i * step + (step - bw) / 2
        y1, y2 = y(max(a, b)), y(min(a, b))
        fill = {"pos": "#2563eb", "neg": "#ea580c", "base": "#64748b"}[kind]
        parts.append(f'<rect x="{x:.1f}" y="{y1:.1f}" width="{bw:.1f}" height="{max(y2-y1,2):.1f}" rx="2" fill="{fill}"/>')
        txt = "" if d is None else f"{d:+.1f}"
        parts.append(f'<text x="{x+bw/2:.1f}" y="{y1-5:.1f}" text-anchor="middle" class="barval">{txt}</text>')
        parts.append(f'<text x="{x+bw/2:.1f}" y="{top+plot_h+18}" text-anchor="middle" class="barlab">{label}</text>')
        if i + 1 < n:
            nx = left + (i + 1) * step + (step - bw) / 2
            yy = y(b if d is None else (b if d >= 0 else a))
            parts.append(f'<line x1="{x+bw:.1f}" y1="{yy:.1f}" x2="{nx:.1f}" y2="{yy:.1f}" stroke="var(--muted-foreground)" stroke-dasharray="2 2"/>')
    parts.append("</svg>")
    return "".join(parts)


def bar_rows(items: list[dict], key: str, label: str) -> str:
    mx = max(abs(x[key]) for x in items) or 1
    out = []
    for x in items:
        v = x[key]
        color = "#2563eb" if v >= 0 else "#ea580c"
        width = abs(v) / mx * 100
        out.append(f'<div class="brow"><span class="blab">{html.escape(x[label])}</span>'
                   f'<span class="btrack"><i style="width:{width:.1f}%;background:{color}"></i></span>'
                   f'<span class="bval">{v:+.2f}</span></div>')
    return "".join(out)


def main() -> None:
    result = json.loads((ROOT / "output/analysis_result.json").read_text(encoding="utf-8"))
    ev = json.loads((ROOT / "output/evaluation.json").read_text(encoding="utf-8"))
    report_md = (ROOT / "output/report.md").read_text(encoding="utf-8")
    gt = pd.read_csv(ROOT / "data/ground_truth/injected_anomalies.csv")
    reason_map = {(r.month, r.store_id): r.business_reason for _, r in gt.iterrows()}
    at = result["attribution"][0]
    inc = result["detection"]["revenue_up_profit_down"]
    sc = result["scenario"]

    countries = sorted({r["country"] for r in result["detection"]["top5"]} |
                       {r["country"] for r in sc["stores"]})
    buttons = '<button class="flt active" data-f="全部">全部国家</button>' + "".join(
        f'<button class="flt" data-f="{html.escape(c)}">{html.escape(c)}</button>' for c in countries)

    top_rows = []
    for i, a in enumerate(result["detection"]["top5"], 1):
        reason = reason_map.get((a["month"], a["store_id"]), "需进一步核查")
        top_rows.append(
            f'<tr data-country="{html.escape(a["country"])}"><td>{i}</td><td>{a["month"]}</td>'
            f'<td>{html.escape(a["country"])}</td><td><b>{html.escape(a["store_name"])}</b></td>'
            f'<td>{html.escape(a["metric_label"])}</td><td class="num">{a["deviation_pct"]:+.1f}</td>'
            f'<td class="num">{a["profit_impact_wan"]:+.2f}</td><td class="num">{a["z_score"]:.1f}</td>'
            f'<td>{html.escape(reason)}</td></tr>'
        )
    scen_rows = []
    badge = {"经营调整": "b1", "规模收缩": "b2", "关停评估": "b3"}
    for s in sc["stores"]:
        scen_rows.append(
            f'<tr data-country="{html.escape(s["country"])}"><td>{html.escape(s["country"])}</td>'
            f'<td><b>{html.escape(s["store_name"])}</b></td><td class="num">{s["base_op_wan"]:+.2f}</td>'
            f'<td class="num">{s["breakeven_rev_wan"]:.2f}</td><td class="num">{s["margin_of_safety_pct"]:+.1f}%</td>'
            f'<td class="num">{s["plan_a_op_wan"]:+.2f}</td><td class="num">{s["plan_b_op_wan"]:+.2f}</td>'
            f'<td class="num">{s["plan_c_op_wan"]:+.2f}</td>'
            f'<td><span class="badge {badge[s["decision"]]}">{s["tier"]} {s["decision"]}</span></td></tr>'
        )
    inc_html = "".join(
        f'<li><b>{x["month"]} {html.escape(x["country"])} {html.escape(x["store_name"])}</b>：'
        f'总收入偏离预算 {x["revenue_dev_pct"]:+.1f}%，毛利偏离 {x["gp_dev_pct"]:+.1f}%，'
        f'营业利润 {x["op_profit_wan"]:+.2f} 万元</li>' for x in inc
    ) or "<li>本期未检出增收不增利事件</li>"

    doc = f"""<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>多国门店经营异常与归因 Agent · 作品集 Demo</title>
<style>
 :root {{ --bg:#f8fafc; --card:#fff; --fg:#0f172a; --muted:#64748b; --border:#e2e8f0; }}
 * {{ box-sizing:border-box }}
 body {{ margin:0; background:var(--bg); color:var(--fg); font:14px/1.65 -apple-system,"PingFang SC","Microsoft YaHei",sans-serif; }}
 .wrap {{ max-width:1120px; margin:0 auto; padding:28px 24px 64px }}
 h1 {{ font-size:25px; margin:0 0 6px; letter-spacing:-.02em }}
 .sub {{ color:var(--muted); margin:0 0 18px }}
 .flts {{ display:flex; flex-wrap:wrap; gap:8px; margin-bottom:20px }}
 .flt {{ border:1px solid var(--border); background:var(--card); color:var(--muted); border-radius:99px;
         padding:5px 14px; font-size:12px; cursor:pointer }}
 .flt.active {{ background:#1d4ed8; color:#fff; border-color:#1d4ed8 }}
 .kpis {{ display:grid; grid-template-columns:repeat(4,1fr); gap:14px; margin-bottom:18px }}
 .kpi {{ background:var(--card); border:1px solid var(--border); border-radius:10px; padding:14px 16px }}
 .kpi .v {{ font-size:22px; font-weight:700; color:#1d4ed8 }}
 .kpi .k {{ color:var(--muted); font-size:12px }}
 .card {{ background:var(--card); border:1px solid var(--border); border-radius:12px; padding:20px 22px; margin-bottom:18px }}
 .card h2 {{ font-size:16px; margin:0 0 12px; padding-bottom:10px; border-bottom:1px solid var(--border) }}
 .chart {{ width:100%; height:auto; display:block }}
 .axis {{ font-size:9px; fill:var(--muted) }} .rowlab {{ font-size:10px; fill:var(--fg) }}
 .hot {{ font-size:12px; font-weight:700; fill:#fff }} .barval {{ font-size:11px; font-weight:600; fill:var(--fg) }}
 .barlab {{ font-size:9px; fill:var(--muted) }}
 table {{ width:100%; border-collapse:collapse; font-size:13px }}
 th,td {{ padding:8px 9px; border-bottom:1px solid var(--border); text-align:left }}
 th {{ color:var(--muted); font-weight:600; font-size:12px }}
 .num {{ text-align:right; font-variant-numeric:tabular-nums }}
 .legend {{ display:flex; gap:18px; font-size:12px; color:var(--muted); margin-top:10px }}
 .dot {{ display:inline-block; width:10px; height:10px; border-radius:2px; margin-right:5px; vertical-align:-1px }}
 .grid2 {{ display:grid; grid-template-columns:1fr 1fr; gap:18px }}
 .brow {{ display:flex; align-items:center; gap:8px; margin:6px 0; font-size:12px }}
 .blab {{ width:160px; color:var(--muted); flex-shrink:0 }}
 .btrack {{ flex:1; height:10px; background:#f1f5f9; border-radius:5px; overflow:hidden }}
 .btrack i {{ display:block; height:100%; border-radius:5px }}
 .bval {{ width:70px; text-align:right; font-variant-numeric:tabular-nums; font-weight:600 }}
 .badge {{ padding:2px 8px; border-radius:99px; font-size:11px; font-weight:600; white-space:nowrap }}
 .b1 {{ background:#dbeafe; color:#1d4ed8 }} .b2 {{ background:#fef3c7; color:#b45309 }}
 .b3 {{ background:#fee2e2; color:#b91c1c }}
 .md h2 {{ font-size:15px; margin:20px 0 8px }} .md h1 {{ font-size:18px; margin:0 0 12px }}
 .md blockquote {{ margin:12px 0; padding:8px 14px; border-left:3px solid #1d4ed8; color:var(--muted); background:#f1f5f9 }}
 .md code {{ background:#f1f5f9; padding:1px 5px; border-radius:4px; font-size:11px }}
 .tag {{ display:inline-block; background:#eff6ff; color:#1d4ed8; border-radius:99px; padding:2px 9px; font-size:11px; margin-left:8px }}
 @media(max-width:720px){{ .kpis{{grid-template-columns:repeat(2,1fr)}} .grid2{{grid-template-columns:1fr}} }}
</style></head><body><div class="wrap">
<h1>多国门店经营异常与归因 Agent <span class="tag">MAD · 三级拆解 · 情景测算 · LLM</span></h1>
<p class="sub">6 国 × 12 门店（含 8 家重点亏损门店） · {result['meta']['period']} · 金额统一折算为人民币万元 · 合成演示数据</p>
<div class="flts">{buttons}</div>
<div class="kpis">
 <div class="kpi"><div class="v">{ev['injected_events']} / {ev['event_level']['tp']}</div><div class="k">注入异常 / 命中事件</div></div>
 <div class="kpi"><div class="v">{ev['event_level']['precision']:.0%} / {ev['event_level']['recall']:.0%}</div><div class="k">事件级 Precision / Recall</div></div>
 <div class="kpi"><div class="v">{ev['max_three_level_closure_error_wan']:.2f} 万元</div><div class="k">三级拆解最大闭合误差</div></div>
 <div class="kpi"><div class="v">{ev['report_traceability_hit_rate']:.0%}</div><div class="k">报告数字溯源命中率</div></div>
</div>
<div class="card"><h2>① 门店异常热力图（12 门店 × 24 月，黑框 = Top5 事件）</h2>
{store_heatmap(result)}
<div class="legend"><span><i class="dot" style="background:#ea580c"></i>异常得分越高颜色越深</span>
<span><i class="dot" style="background:#0f172a"></i>Top5 最值得看的异常事件</span></div></div>
<div class="card"><h2>② Top5 业绩异动与业务原因对照</h2>
<table><thead><tr><th>#</th><th>月份</th><th>国家</th><th>门店</th><th>异动指标</th>
<th class="num">偏差</th><th class="num">利润影响(万)</th><th class="num">z 值</th><th>业务原因（Ground Truth）</th></tr></thead>
<tbody>{''.join(top_rows)}</tbody></table>
<h2 style="margin-top:18px">增收不增利识别</h2><ul>{inc_html}</ul></div>
<div class="card"><h2>③ 三级拆解归因 · 增收不增利案例：{at['month']} {html.escape(at['country'])} {html.escape(at['store_name'])}（vs {at['prev_month']}）</h2>
<p style="color:var(--muted);margin:0 0 12px">营收 {at['revenue_change_wan']:+.2f} 万 → 毛利 {at['gp_change_wan']:+.2f} 万 → 营业利润 {at['op_change_wan']:+.2f} 万 → 净利润 {at['net_change_wan']:+.2f} 万</p>
<div class="grid2"><div>
<b style="font-size:13px">营收层驱动（万元）</b>{bar_rows(at['revenue_factors'], 'amount_wan', 'name')}
</div><div>
<b style="font-size:13px">车型毛利贡献（万元）</b>{bar_rows(at['model_segment_gp'], 'delta_gp_wan', 'segment')}
</div></div>
<p style="font-size:12px;color:var(--muted);margin:12px 0 4px">售后进场台次 {at['service_visits']:.1f} 台（环比 {at['service_visits_change_pct']:+.1f}%）；库龄结构变化：
{'，'.join(f'{k} {v:+.1f}pp' for k, v in at['inventory_age_delta_pp'].items())}</p>
{bridge_chart(at)}</div>
<div class="card"><h2>④ 8 家重点亏损门店情景测算与分层处置（{sc['month']}）</h2>
<p style="color:var(--muted);margin:0 0 12px">A 经营调整：售后 +10% / 衍生 +8% / 营销 −10%；B 规模收缩：租金人力 −35% / 销量 −5%；C 库存清理：90天以上库存 6% 折让清库 50%</p>
<table><thead><tr><th>国家</th><th>门店</th><th class="num">基准营业利润</th><th class="num">盈亏平衡收入</th>
<th class="num">安全边际</th><th class="num">A 经营调整</th><th class="num">B 规模收缩</th><th class="num">C 库存清理</th><th>分层处置</th></tr></thead>
<tbody>{''.join(scen_rows)}</tbody></table>
<p style="margin:12px 0 0">分层结果：<b>经营调整 {sc['decision_counts']['经营调整']} 家 · 规模收缩 {sc['decision_counts']['规模收缩']} 家 · 关停评估 {sc['decision_counts']['关停评估']} 家</b></p></div>
<div class="card md"><h2>⑤ AI 中文经营诊断报告</h2>{markdown.markdown(report_md)}</div>
</div>
<script>
const btns=document.querySelectorAll('.flt');
btns.forEach(b=>b.addEventListener('click',()=>{{
  btns.forEach(x=>x.classList.remove('active')); b.classList.add('active');
  const f=b.dataset.f;
  document.querySelectorAll('tbody tr, svg rect[data-country]').forEach(el=>{{
    const c=el.dataset.country; if(!c) return;
    el.style.display=(f==='全部'||c===f)?'':'none';
  }});
}}));
</script></body></html>"""
    (ROOT / "output/dashboard.html").write_text(doc, encoding="utf-8")
    print("dashboard -> output/dashboard.html")


if __name__ == "__main__":
    main()
