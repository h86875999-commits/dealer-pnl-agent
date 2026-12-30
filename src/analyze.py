"""
Step 1: 多国多门店 MAD 异常检测 → Top5 打分 →「营收-毛利-净利」三级拆解 → 8 家亏损门店情景测算

对应简历能力：
  - 门店业务评估：6 国 × 12 门店经营跟踪，定位业绩偏差
  - 异动归因：识别「增收不增利」，按车型毛利贡献、售后进场台次、库龄结构定位根因
  - 情景测算：8 家重点亏损门店敏感性分析，输出经营调整 / 规模收缩 / 关停分层处置建议

所有输出金额统一为「万元」，数字带 source 字段，供后续 LLM 报告溯源校验。

运行：python3 src/analyze.py
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
METRIC_LABEL = {
    "new_car_rev": "新车收入",
    "new_car_gm_pct": "新车毛利率",
    "service_visits": "售后进场台次",
    "service_gp": "售后毛利",
    "derivative_gp": "衍生毛利",
    "total_exp": "门店总费用",
    "op_profit": "营业利润",
    "age_90plus_pct": "90天以上库龄占比",
}
Z_THRESHOLD = 3.2
SIGMA_FLOOR = {"new_car_gm_pct": 0.011, "age_90plus_pct": 0.025, "op_profit": 0.016,
               "service_visits": 0.022, "new_car_rev": 0.022, "service_gp": 0.022,
               "derivative_gp": 0.022, "total_exp": 0.022}
DEV_THRESHOLD = {"new_car_gm_pct": 0.016, "age_90plus_pct": 0.050, "op_profit": 0.016,
                 "service_visits": 0.090, "new_car_rev": 0.090, "service_gp": 0.090,
                 "derivative_gp": 0.090, "total_exp": 0.090}
TOP_N = 5
EXP_COLS = ["personnel_exp", "rent_exp", "marketing_exp", "finance_exp", "other_exp"]
EXP_LABEL = {"personnel_exp": "人力费用", "rent_exp": "租金费用", "marketing_exp": "营销费用",
             "finance_exp": "财务费用", "other_exp": "其他费用"}


def wan(x: float) -> float:
    return round(float(x) / 10000.0, 2)


def detect(pnl: pd.DataFrame, z_threshold: float = Z_THRESHOLD,
           dev_multiplier: float = 1.0) -> tuple[pd.DataFrame, dict]:
    records = []
    for _, r in pnl.iterrows():
        for m in METRIC_LABEL:
            a, b = float(r[m]), float(r[f"budget_{m}"])
            # 信号口径：利润指标用「利润偏差 / 总收入」避免近零基数爆炸；毛利率用百分点差
            if m == "op_profit":
                dev = (a - b) / abs(float(r.total_rev))
            elif m in ("new_car_gm_pct", "age_90plus_pct"):
                dev = a - b
            else:
                dev = (a - b) / abs(b)
            dev_pct = round(dev * 100, 1)
            # 估算对营业利润的金额影响（元）
            if m == "new_car_rev":
                impact = (a - b) * float(r["new_car_gm_pct"])
            elif m == "new_car_gm_pct":
                impact = float(r["new_car_rev"]) * (a - b)
            elif m == "service_visits":
                impact = (a - b) * float(r["service_ticket"]) * float(r["service_gm_pct"])
            elif m == "service_gp":
                impact = a - b
            elif m == "derivative_gp":
                impact = a - b
            elif m == "age_90plus_pct":
                impact = float(r["new_car_rev"]) * (a - b) * 0.06  # 库龄恶化对应的清库折价损失估计
            elif m == "total_exp":
                impact = -(a - b)
            else:
                impact = a - b
            records.append({
                "month": r.month, "store_id": r.store_id, "store_name": r.store_name,
                "country": r.country_name, "is_focus_loss": bool(r.is_focus_loss),
                "metric": m, "metric_label": METRIC_LABEL[m],
                "actual": a, "budget": b, "dev_rate": dev, "dev_pct": dev_pct, "profit_impact": impact,
            })
    df = pd.DataFrame(records)
    # 按「是否重点亏损门店」分组估计稳健尺度，避免不同成熟度门店的波动混在一起
    for flag in [True, False]:
        for m in METRIC_LABEL:
            mask = (df.is_focus_loss == flag) & (df.metric == m)
            med = float(df.loc[mask, "dev_rate"].median())
            mad = float((df.loc[mask, "dev_rate"] - med).abs().median())
            sigma = max(1.4826 * mad, SIGMA_FLOOR[m])
            df.loc[mask, "z_score"] = (df.loc[mask, "dev_rate"] - med).abs() / sigma

    # 标注「增收不增利」门店月
    rev = pnl.set_index(["month", "store_id"])
    inc_not_profit = {}
    for (m, s), r in rev.iterrows():
        cond = (r.total_rev / r.budget_total_rev - 1 > 0.05) and (
            r.total_gp / r.budget_total_gp - 1 < -0.03 or r.op_profit / r.budget_op_profit < -0.10
        )
        inc_not_profit[(m, s)] = cond
    df["revenue_up_profit_down"] = [inc_not_profit[(r.month, r.store_id)] for _, r in df.iterrows()]

    df["impact_rank"] = df.profit_impact.abs().rank(pct=True)
    df["dev_rank"] = df.dev_rate.abs().rank(pct=True)
    df["priority"] = (df.revenue_up_profit_down | df.is_focus_loss).astype(float)
    df["score"] = 100 * (
        0.45 * np.minimum(df.z_score / 8.0, 1.0)
        + 0.25 * df.impact_rank
        + 0.15 * df.dev_rank
        + 0.15 * df.priority
    )
    df["is_anomaly"] = [
        (r.z_score >= z_threshold) and (abs(r.dev_rate) >= DEV_THRESHOLD[r.metric] * dev_multiplier)
        for _, r in df.iterrows()
    ]
    params = {
        "signal": "金额/台次=(实际-预算)/预算；营业利润=(实际-预算)/总收入；新车毛利率=百分点差",
        "scale": "按【重点亏损店 / 成熟店】分组估计 1.4826*MAD，按指标设波动下限",
        "z_threshold": round(float(z_threshold), 2),
        "dev_multiplier": round(float(dev_multiplier), 2),
        "abs_deviation_threshold": f"利润/毛利率 {1.6 * dev_multiplier:.1f}%；其他 {9.0 * dev_multiplier:.1f}%",
        "score_weights": {"z_score": 0.45, "profit_impact": 0.25, "deviation": 0.15, "priority": 0.15},
        "top_n": TOP_N,
    }
    return df, params


def to_anomaly(r) -> dict:
    return {
        "month": r.month, "store_id": r.store_id, "store_name": r.store_name,
        "country": r.country, "is_focus_loss": bool(r.is_focus_loss),
        "metric": r.metric, "metric_label": r.metric_label,
        "deviation_pct": r.dev_pct,
        "profit_impact_wan": wan(r.profit_impact),
        "z_score": round(r.z_score, 1), "score": round(r.score, 1),
        "revenue_up_profit_down": bool(r.revenue_up_profit_down),
        "source": f"store_monthly_pnl.csv | {r.month} | {r.store_id} | {r.metric}",
    }


def three_level_attribution(month: str, store: str, pnl: pd.DataFrame, seg: pd.DataFrame, inv: pd.DataFrame) -> dict:
    """「营收 → 毛利 → 净利」三级拆解，严格闭合。"""
    sub = pnl[pnl.store_id == store].sort_values("month").set_index("month")
    i = list(sub.index).index(month)
    m0, m1 = list(sub.index)[i - 1], month
    r0, r1 = sub.loc[m0], sub.loc[m1]

    # 一级：营收拆解（量价连环替代）
    dq, dp = r1.new_car_volume - r0.new_car_volume, r1.new_car_price - r0.new_car_price
    new_q_eff, new_p_eff = dq * r0.new_car_price, r1.new_car_volume * dp
    dv, dt = r1.service_visits - r0.service_visits, r1.service_ticket - r0.service_ticket
    srv_q_eff, srv_p_eff = dv * r0.service_ticket, r1.service_visits * dt
    der_eff = r1.derivative_rev - r0.derivative_rev
    rev_factors = [
        {"name": "新车销量效应", "amount_wan": round(new_q_eff, 2)},
        {"name": "新车均价效应", "amount_wan": round(new_p_eff, 2)},
        {"name": "售后台次效应", "amount_wan": round(srv_q_eff, 2)},
        {"name": "售后单车产值效应", "amount_wan": round(srv_p_eff, 2)},
        {"name": "衍生收入变动", "amount_wan": wan(der_eff)},
    ]
    rev_change = r1.total_rev - r0.total_rev

    # 二级：毛利拆解（收入效应 + 毛利率效应）
    gp_factors = []
    for label, rev0, rev1, gm0, gm1 in [
        ("新车毛利", r0.new_car_rev, r1.new_car_rev, r0.new_car_gm_pct, r1.new_car_gm_pct),
        ("售后毛利", r0.service_rev, r1.service_rev, r0.service_gm_pct, r1.service_gm_pct),
        ("衍生毛利", r0.derivative_rev, r1.derivative_rev, r0.derivative_gm_pct, r1.derivative_gm_pct),
    ]:
        gp_factors.append({"name": f"{label}·收入效应", "amount_wan": wan((rev1 - rev0) * gm0)})
        gp_factors.append({"name": f"{label}·毛利率效应", "amount_wan": wan(rev1 * (gm1 - gm0))})
    gp_change = r1.total_gp - r0.total_gp

    # 三级：营业利润拆解（毛利 − 五项费用）
    exp_factors = [{"name": EXP_LABEL[c], "amount_wan": wan(-(r1[c] - r0[c]))} for c in EXP_COLS]
    op_change = r1.op_profit - r0.op_profit
    seg0 = seg[(seg.store_id == store) & (seg.month == m0)].set_index("segment")
    seg1 = seg[(seg.store_id == store) & (seg.month == m1)].set_index("segment")
    seg_contrib = [
        {"segment": s, "delta_gp_wan": wan(seg1.loc[s, "gross_profit"] - seg0.loc[s, "gross_profit"]),
         "gp_wan": wan(seg1.loc[s, "gross_profit"]), "gm_pct": round(float(seg1.loc[s, "gm_pct"]) * 100, 1)}
        for s in seg1.index
    ]
    inv1 = inv[(inv.store_id == store) & (inv.month == m1)].set_index("bucket")
    inv0 = inv[(inv.store_id == store) & (inv.month == m0)].set_index("bucket")
    age_share = {b: round(float(inv1.loc[b, "units"]) / float(inv1.units.sum()) * 100, 1) for b in inv1.index}
    age_delta = {b: round((float(inv1.loc[b, "units"]) / float(inv1.units.sum())
                           - float(inv0.loc[b, "units"]) / float(inv0.units.sum())) * 100, 1) for b in inv1.index}

    return {
        "month": m1, "prev_month": m0, "store_id": store, "store_name": r1.store_name,
        "country": r1.country_name,
        "revenue_change_wan": wan(rev_change), "revenue_factors": rev_factors,
        "revenue_closure_error_wan": round(wan(rev_change) - sum(f["amount_wan"] for f in rev_factors), 2),
        "gp_change_wan": wan(gp_change), "gp_factors": gp_factors,
        "gp_closure_error_wan": round(wan(gp_change) - sum(f["amount_wan"] for f in gp_factors), 2),
        "op_change_wan": wan(op_change),
        "op_closure_error_wan": wan(op_change - (gp_change - sum(r1[c] - r0[c] for c in EXP_COLS))),
        "exp_factors": exp_factors,
        "net_change_wan": wan(r1.net_profit - r0.net_profit),
        "model_segment_gp": seg_contrib,
        "inventory_age_share_pct": age_share,
        "inventory_age_delta_pp": age_delta,
        "service_visits": round(float(r1.service_visits), 1),
        "service_visits_change_pct": round(float(r1.service_visits / r0.service_visits - 1) * 100, 1),
    }


DEFAULT_SCENARIO = {
    "a_service_uplift": 0.10,      # A 经营调整：售后毛利提升
    "a_deriv_uplift": 0.08,        # A 经营调整：衍生毛利提升
    "a_marketing_cut": 0.10,       # A 经营调整：营销费用压降
    "b_rent_labor_cut": 0.35,      # B 规模收缩：租金与人力压降
    "b_new_keep": 0.95,            # B 规模收缩：新车毛利保留
    "b_service_keep": 0.97,        # B 规模收缩：售后毛利保留
    "b_deriv_keep": 0.95,          # B 规模收缩：衍生毛利保留
    "c_clear_share": 0.50,         # C 库存清理：90 天以上库存清库比例
    "c_discount": 0.06,            # C 库存清理：清库折让率
    "b_accept_threshold": -5.0,    # B 方案营业利润阈值（万元），高于此值可收缩保店
}


def scenario_matrix(pnl: pd.DataFrame, inv: pd.DataFrame, month: str,
                    params: dict | None = None) -> list[dict]:
    """对 8 家重点亏损门店做情景测算与分层处置建议（假设可调，默认口径与原版一致）。"""
    p = {**DEFAULT_SCENARIO, **(params or {})}
    sub = pnl[(pnl.is_focus_loss) & (pnl.month == month)]
    out = []
    for _, r in sub.iterrows():
        inv90 = inv[(inv.store_id == r.store_id) & (inv.month == month) & (inv.bucket == "90天以上")]
        inv90_cost = float(inv90.cost_amount.iloc[0]) if len(inv90) else 0.0
        base_op = float(r.op_profit)
        # A 经营调整：新车毛利不变，售后/衍生提升，营销费用压降
        a_gp = (float(r.new_car_gp) + float(r.service_gp) * (1 + p["a_service_uplift"])
                + float(r.derivative_gp) * (1 + p["a_deriv_uplift"]))
        a_exp = float(r.total_exp) - float(r.marketing_exp) * p["a_marketing_cut"]
        a_op = a_gp - a_exp
        # B 规模收缩
        b_gp = (float(r.new_car_gp) * p["b_new_keep"] + float(r.service_gp) * p["b_service_keep"]
                + float(r.derivative_gp) * p["b_deriv_keep"])
        b_exp = float(r.total_exp) - (float(r.rent_exp) + float(r.personnel_exp)) * p["b_rent_labor_cut"]
        b_op = b_gp - b_exp
        # C 库存清理
        discount_loss = inv90_cost * p["c_clear_share"] * p["c_discount"]
        c_op = base_op - discount_loss
        c_cash = inv90_cost * p["c_clear_share"]
        base_be = float(r.breakeven_rev)
        be_a = a_exp / (
            a_gp / (float(r.new_car_rev) + float(r.service_rev) * (1 + p["a_service_uplift"])
                    + float(r.derivative_rev) * (1 + p["a_deriv_uplift"]))
        )
        if a_op > 0 and be_a < r.total_rev:
            decision, tier = "经营调整", "Tier-1"
        elif b_op > p["b_accept_threshold"]:
            decision, tier = "规模收缩", "Tier-2"
        else:
            decision, tier = "关停评估", "Tier-3"
        out.append({
            "month": month, "store_id": r.store_id, "store_name": r.store_name, "country": r.country_name,
            "base_op_wan": wan(base_op), "breakeven_rev_wan": wan(base_be),
            "margin_of_safety_pct": round(float(r.margin_of_safety_pct) * 100, 1),
            "plan_a_op_wan": wan(a_op), "plan_b_op_wan": wan(b_op), "plan_c_op_wan": wan(c_op),
            "plan_c_cash_release_wan": wan(c_cash),
            "decision": decision, "tier": tier,
            "source": f"store_monthly_pnl.csv + inventory_age.csv | {month} | {r.store_id}",
        })
    return out


def build_result(pnl: pd.DataFrame, seg: pd.DataFrame, inv: pd.DataFrame,
                 z_threshold: float = Z_THRESHOLD, dev_multiplier: float = 1.0,
                 scenario_params: dict | None = None) -> dict:
    """纯计算入口（不写文件）：检测 + Top5 + 归因 + 情景 + evidence，供脚本与 Streamlit 共用。"""
    scored, params = detect(pnl, z_threshold=z_threshold, dev_multiplier=dev_multiplier)
    anomalies = scored[scored.is_anomaly].sort_values("score", ascending=False)
    # Top5 按「门店 × 月份」去重，保证覆盖 5 个最值得看的异常事件
    top5 = anomalies.drop_duplicates(subset=["month", "store_id"], keep="first").head(TOP_N)
    focus = list(dict.fromkeys(zip(top5.month, top5.store_id)))
    # 「增收不增利」门店月优先作为归因演示对象（简历招牌场景）
    focus.sort(key=lambda x: 0 if bool(scored[(scored.month == x[0]) & (scored.store_id == x[1])]
                                        .revenue_up_profit_down.iloc[0]) else 1)
    attributions = [three_level_attribution(m, s, pnl, seg, inv) for m, s in focus[:2]]
    latest = pnl.month.max()
    scenarios = scenario_matrix(pnl, inv, latest, params=scenario_params)

    result = {
        "meta": {
            "company": "跨国汽车经销商集团（合成演示数据）",
            "scope": "6 国 × 12 门店，其中 8 家重点亏损门店",
            "period": f"{pnl.month.min()} ~ {pnl.month.max()}",
            "currency": "统一折算为人民币万元（CNY 万元）",
            "basis": "实际 vs 预算基线（预算已含季节性）",
        },
        "detection": {
            "method": "MAD 稳健异常检测 + 加权打分 + 增收不增利识别",
            "params": params,
            "anomalies_all": [to_anomaly(r) for _, r in anomalies.iterrows()],
            "top5": [to_anomaly(r) for _, r in top5.iterrows()],
            "revenue_up_profit_down": [],
        },
        "attribution": attributions,
        "scenario": {"month": latest, "stores": scenarios,
                     "decision_counts": {d: sum(x["decision"] == d for x in scenarios)
                                         for d in ["经营调整", "规模收缩", "关停评估"]}},
        "scoreboard": [
            {"month": r.month, "store_id": r.store_id, "country": r.country,
             "metric": r.metric, "deviation_pct": r.dev_pct,
             "z_score": round(r.z_score, 1), "score": round(r.score, 1),
             "is_anomaly": bool(r.is_anomaly), "is_top5": False}
            for _, r in scored.iterrows()
        ],
    }
    top_keys = {(a["month"], a["store_id"], a["metric"]) for a in result["detection"]["top5"]}
    for s in result["scoreboard"]:
        s["is_top5"] = (s["month"], s["store_id"], s["metric"]) in top_keys
    # 用真实标注覆盖「增收不增利」清单
    inc = []
    for (m, s), flag in {
        (r.month, r.store_id): bool(r.total_rev / r.budget_total_rev - 1 > 0.05 and
                                    (r.total_gp / r.budget_total_gp - 1 < -0.03 or r.op_profit / r.budget_op_profit < -0.10))
        for _, r in pnl.iterrows()
    }.items():
        if flag:
            row = pnl[(pnl.month == m) & (pnl.store_id == s)].iloc[0]
            inc.append({"month": m, "store_id": s, "store_name": row.store_name,
                        "country": row.country_name, "revenue_dev_pct": round((row.total_rev / row.budget_total_rev - 1) * 100, 1),
                        "gp_dev_pct": round((row.total_gp / row.budget_total_gp - 1) * 100, 1),
                        "op_profit_wan": wan(row.op_profit)})
    result["detection"]["revenue_up_profit_down"] = inc

    # evidence：报告中所有允许出现的数字
    ev = {"percentages": [], "amounts": [], "scores": [], "counts": []}
    for a in result["detection"]["top5"] + result["detection"]["anomalies_all"]:
        ev["percentages"].append(abs(a["deviation_pct"]))
        ev["amounts"].append(abs(a["profit_impact_wan"]))
        ev["scores"].extend([abs(a["z_score"]), abs(a["score"])])
    for x in inc:
        ev["percentages"].extend([abs(x["revenue_dev_pct"]), abs(x["gp_dev_pct"])])
        ev["amounts"].append(abs(x["op_profit_wan"]))
    for at in result["attribution"]:
        ev["amounts"].extend([abs(at["revenue_change_wan"]), abs(at["gp_change_wan"]),
                              abs(at["op_change_wan"]), abs(at["net_change_wan"])])
        for grp in ["revenue_factors", "gp_factors", "exp_factors"]:
            ev["amounts"].extend(abs(f["amount_wan"]) for f in at[grp])
        ev["amounts"].extend(abs(s["delta_gp_wan"]) for s in at["model_segment_gp"])
        ev["amounts"].extend(abs(s["gp_wan"]) for s in at["model_segment_gp"])
        ev["percentages"].extend(abs(s["gm_pct"]) for s in at["model_segment_gp"])
        ev["percentages"].extend(abs(v) for v in at["inventory_age_share_pct"].values())
        ev["percentages"].extend(abs(v) for v in at["inventory_age_delta_pp"].values())
        ev["percentages"].append(abs(at["service_visits_change_pct"]))
        ev["counts"].append(at["service_visits"])
    for s in scenarios:
        ev["amounts"].extend([abs(s[k]) for k in ["base_op_wan", "breakeven_rev_wan", "plan_a_op_wan",
                                                  "plan_b_op_wan", "plan_c_op_wan", "plan_c_cash_release_wan"]])
        ev["percentages"].append(abs(s["margin_of_safety_pct"]))
    ev["counts"].append(len(result["detection"]["anomalies_all"]))
    ev["counts"].append(TOP_N)
    ev["percentages"] = sorted({round(x, 1) for x in ev["percentages"]})
    ev["amounts"] = sorted({round(x, 2) for x in ev["amounts"]})
    ev["scores"] = sorted({round(x, 1) for x in ev["scores"]})
    ev["counts"] = sorted({round(x, 1) for x in ev["counts"]})
    result["evidence"] = ev
    return result


def main() -> None:
    pnl = pd.read_csv(ROOT / "data/raw/store_monthly_pnl.csv")
    seg = pd.read_csv(ROOT / "data/raw/model_segment_gp.csv")
    inv = pd.read_csv(ROOT / "data/raw/inventory_age.csv")
    result = build_result(pnl, seg, inv)
    attributions = result["attribution"]
    scenarios = result["scenario"]["stores"]

    out = ROOT / "output"
    out.mkdir(exist_ok=True)
    (out / "analysis_result.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    pd.DataFrame(result["detection"]["anomalies_all"]).to_csv(out / "anomalies_all.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(result["detection"]["top5"]).to_csv(out / "top_anomalies.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(result["detection"]["revenue_up_profit_down"]).to_csv(out / "revenue_up_profit_down.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(scenarios).to_csv(out / "scenario_matrix.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame([{"month": a["month"], "store_id": a["store_id"], **{
        f["name"]: f["amount_wan"] for f in a["revenue_factors"] + a["gp_factors"] + a["exp_factors"]}}
        for a in attributions]).to_csv(out / "attribution_three_level.csv", index=False, encoding="utf-8-sig")

    print(json.dumps({
        "anomalies_detected": len(result["detection"]["anomalies_all"]),
        "top5": [(x["month"], x["store_id"], x["metric_label"], x["deviation_pct"]) for x in result["detection"]["top5"]],
        "revenue_up_profit_down_count": len(result["detection"]["revenue_up_profit_down"]),
        "attribution": [(a["month"], a["store_id"], a["revenue_change_wan"], a["gp_change_wan"], a["op_change_wan"]) for a in attributions],
        "max_closure_error_wan": max(max(abs(a["revenue_closure_error_wan"]), abs(a["gp_closure_error_wan"]),
                                         abs(a["op_closure_error_wan"])) for a in attributions),
        "decision_counts": result["scenario"]["decision_counts"],
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
