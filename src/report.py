"""
Step 2: 结构化数字 → 中文经营诊断报告 + 数字溯源校验

LLM 只消费带 source 的 analysis_result.json，不接触原始表；报告里的每个数字
再由 verify_numbers() 回查 evidence，未命中即标记为疑似幻觉。
未设置 LLM_API_KEY 时自动降级为离线确定性模板，保证可离线演示。

运行：python3 src/report.py
"""

from __future__ import annotations

import json
import os
import re
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[1]

SYSTEM_PROMPT = """你是一名跨国汽车经销商集团的经营分析专家，为管理层撰写月度门店经营诊断报告。
硬性规则：
1. 只能使用给定 JSON 中的数字，禁止自行推算、四舍五入出新数字或编造任何数值。
2. 金额统一用「万元」保留 2 位小数，百分比保留 1 位小数。
3. 每个含数字的结论后用方括号标注来源，如 [2024-06 / CN-CQ02]。
4. 严格区分「异常事实」与「处置建议」，建议不要冒充事实。
5. 输出 Markdown，结构固定为：## 一、6 国门店经营概览 / ## 二、Top5 业绩异动与增收不增利 / ## 三、三级拆解归因 / ## 四、8 家重点亏损门店情景测算与分层处置 / ## 五、口径与局限。
6. 语气专业简洁，不写空泛套话。"""


def call_llm(user_prompt: str, api_key: str | None = None, base_url: str | None = None,
             model: str | None = None) -> str | None:
    key = api_key or os.getenv("LLM_API_KEY")
    if not key:
        return None
    base = (base_url or os.getenv("LLM_BASE_URL", "https://api.openai.com/v1")).rstrip("/")
    model = model or os.getenv("LLM_MODEL", "gpt-4o-mini")
    try:
        resp = requests.post(
            f"{base}/chat/completions",
            headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
            json={"model": model, "temperature": 0.2, "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ]}, timeout=60,
        )
        resp.raise_for_status()
        return resp.json()["choices"][0]["message"]["content"].strip()
    except Exception as exc:
        print(f"[warn] LLM 调用失败，降级为离线模板：{exc}")
        return None


def template_report(result: dict) -> str:
    top5 = result["detection"]["top5"]
    inc = result["detection"]["revenue_up_profit_down"]
    at = result["attribution"][0]
    sc = result["scenario"]
    lines = [
        f"# 多国门店经营诊断报告（{result['meta']['period']}）", "",
        "## 一、6 国门店经营概览",
        f"覆盖 {result['meta']['scope']}，金额统一折算为人民币万元。基于「实际 vs 预算基线」的 MAD 稳健检测，"
        f"共识别 {len(result['detection']['anomalies_all'])} 条指标级显著偏差，按门店 × 月份去重后取综合分最高的 {len(top5)} 个异常事件。",
        "",
        "## 二、Top5 业绩异动与增收不增利",
        "| # | 月份 | 国家 | 门店 | 异动指标 | 偏差 | 利润影响（万元） | z 值 | 综合分 |",
        "|---|---|---|---|---|---:|---:|---:|---:|",
    ]
    for i, a in enumerate(top5, 1):
        unit = "个百分点" if a["metric"] in ("new_car_gm_pct", "age_90plus_pct") else ("占总收入%" if a["metric"] == "op_profit" else "%")
        lines.append(
            f"| {i} | {a['month']} | {a['country']} | {a['store_name']} | {a['metric_label']} | "
            f"{a['deviation_pct']:+.1f}{unit} | {a['profit_impact_wan']:+.2f} | {a['z_score']:.1f} | {a['score']:.1f} |"
        )
    if inc:
        lines += ["", "**增收不增利识别**："]
        for x in inc:
            lines.append(
                f"- {x['month']} {x['country']} {x['store_name']}：总收入偏离预算 {x['revenue_dev_pct']:+.1f}%，"
                f"但毛利偏离 {x['gp_dev_pct']:+.1f}%，营业利润 {x['op_profit_wan']:+.2f} 万元。"
            )
    lines += ["", "## 三、三级拆解归因（营收 → 毛利 → 净利）",
              f"以 **{at['month']} {at['country']} {at['store_name']}** 相对 **{at['prev_month']}** 为例："
              f"营收变动 **{at['revenue_change_wan']:+.2f} 万元**，毛利变动 **{at['gp_change_wan']:+.2f} 万元**，"
              f"营业利润变动 **{at['op_change_wan']:+.2f} 万元**，净利润变动 **{at['net_change_wan']:+.2f} 万元**。",
              "", "**① 营收层拆解**", "", "| 驱动因素 | 变动（万元） |", "|---|---:|"]
    for f in at["revenue_factors"]:
        lines.append(f"| {f['name']} | {f['amount_wan']:+.2f} |")
    lines += [f"| 合计（闭合误差 {at['revenue_closure_error_wan']:.2f} 万元） | {at['revenue_change_wan']:+.2f} |",
              "", "**② 毛利层拆解**", "", "| 驱动因素 | 变动（万元） |", "|---|---:|"]
    for f in at["gp_factors"]:
        lines.append(f"| {f['name']} | {f['amount_wan']:+.2f} |")
    lines += [f"| 合计（闭合误差 {at['gp_closure_error_wan']:.2f} 万元） | {at['gp_change_wan']:+.2f} |",
              "", "**③ 净利层拆解**", "", "| 费用因素 | 对营业利润影响（万元） |", "|---|---:|"]
    for f in at["exp_factors"]:
        lines.append(f"| {f['name']} | {f['amount_wan']:+.2f} |")
    lines += ["", "**车型毛利贡献**", "", "| 细分市场 | 本月毛利（万元） | 环比变动（万元） | 毛利率 |", "|---|---:|---:|---:|"]
    for s in at["model_segment_gp"]:
        lines.append(f"| {s['segment']} | {s['gp_wan']:.2f} | {s['delta_gp_wan']:+.2f} | {s['gm_pct']:.1f}% |")
    lines += ["", f"**售后进场台次**：{at['service_visits']:.1f} 台，环比 {at['service_visits_change_pct']:+.1f}%。",
              "", "**库龄结构变化（百分点）**：" + "，".join(
                  f"{k} {v:+.1f}pp（占比 {at['inventory_age_share_pct'][k]:.1f}%）"
                  for k, v in at["inventory_age_delta_pp"].items()),
              "", "## 四、8 家重点亏损门店情景测算与分层处置",
              f"以 {sc['month']} 为基准，对 8 家重点亏损门店测算盈亏平衡点并模拟三类杠杆："
              "A 经营调整（售后 +10%、衍生 +8%、营销费用 −10%）、"
              "B 规模收缩（租金与人力 −35%、销量 −5%）、"
              "C 库存清理（90 天以上库存按 6% 折让清库 50%）。",
              "", "| 门店 | 基准营业利润 | 盈亏平衡收入 | 安全边际 | A 经营调整 | B 规模收缩 | C 库存清理 | 分层建议 |",
              "|---|---:|---:|---:|---:|---:|---:|---|"]
    for s in sc["stores"]:
        lines.append(
            f"| {s['country']} {s['store_name']} | {s['base_op_wan']:+.2f} | {s['breakeven_rev_wan']:.2f} | "
            f"{s['margin_of_safety_pct']:+.1f}% | {s['plan_a_op_wan']:+.2f} | {s['plan_b_op_wan']:+.2f} | "
            f"{s['plan_c_op_wan']:+.2f} | **{s['tier']} {s['decision']}** |"
        )
    c = sc["decision_counts"]
    lines += ["", f"分层结果：经营调整 {c['经营调整']} 家、规模收缩 {c['规模收缩']} 家、关停评估 {c['关停评估']} 家。",
              "> 库存清理短期压低账面利润，但释放现金并降低 90 天以上库龄占比，需与资金成本联合评估。",
              "", "## 五、口径与局限",
              "- 门店金额按统一汇率折算为人民币万元；预算已含季节性，实际与预算偏差构成异常信号。",
              f"- 异常判定：稳健 z 值 ≥ {result['detection']['params']['z_threshold']}；利润类偏差按「占收入比」标准化，避免近零利润基数放大。",
              "- 三级拆解采用固定连环替代顺序，交互项归属随顺序变化，但各层合计严格闭合。",
              "- 本报告基于合成演示数据，结论仅用于方法展示，不构成真实处置决策。"]
    return "\n".join(lines)


def verify_numbers(report: str, result: dict) -> dict:
    ev = result["evidence"]
    allowed = set(ev["percentages"]) | set(ev["amounts"]) | set(ev["scores"]) | set(ev["counts"])
    # 情景假设参数与库龄分桶标签（31-60天 / 61-90天 / 90天以上）属结构性白名单
    structural = {2024, 2025, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 24, 25, 30, 31, 35, 50, 60, 61, 90,
                  float(result["detection"]["params"]["z_threshold"]),
                  round(result["detection"]["params"]["z_threshold"], 1)}
    tokens = re.findall(r"-?\d[\d,]*(?:\.\d+)?", report)
    values = []
    for t in tokens:
        try:
            values.append(float(t.replace(",", "")))
        except ValueError:
            continue
    flagged = []
    for v in values:
        av = abs(v)
        if av in structural or av in allowed:
            continue
        if any(abs(av - x) < 0.02 for x in allowed):
            continue
        flagged.append(v)
    return {
        "total_numbers": len(values),
        "unverified_numbers": sorted(set(flagged)),
        "traceability_hit_rate": round(1 - len(flagged) / max(len(values), 1), 4),
        "method": "回查 analysis_result.json.evidence（含结构性白名单）",
    }


def main() -> None:
    result = json.loads((ROOT / "output/analysis_result.json").read_text(encoding="utf-8"))
    payload = {"meta": result["meta"], "top5": result["detection"]["top5"],
               "revenue_up_profit_down": result["detection"]["revenue_up_profit_down"],
               "attribution": result["attribution"][:1], "scenario": result["scenario"]}
    llm_text = call_llm("以下是经确定性计算经营分析结果（金额单位：万元），请据此撰写报告：\n\n"
                        + json.dumps(payload, ensure_ascii=False, indent=2))
    mode = "llm" if llm_text else "offline_template"
    report = llm_text or template_report(result)
    out = ROOT / "output"
    (out / "report.md").write_text(report, encoding="utf-8")
    check = {"mode": mode, **verify_numbers(report, result)}
    (out / "hallucination_check.json").write_text(json.dumps(check, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(check, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
