"""
Step 0: 生成「6 国 × 12 门店」汽车经销商合成损益与经营驱动数据 + 注入异常 Ground Truth

贴合简历业务口径：
  - 6 国：中国 / 德国 / 美国 / 英国 / 巴西 / 澳大利亚，每国 2 家门店，共 12 家；
    其中各国第 2 家为「8 家重点亏损门店」，与情景测算对象一致。
  - 损益四大板块：新车、售后、衍生、费用。
  - 经营指标：盈亏平衡点、综合毛利率、单车毛利、售后进场台次、库龄结构、初始投资预测对比。
  - 底层驱动推导全部金额，保证「营收→毛利→净利」三级拆解与连环替代严格闭合。
  - 注入 7 个已知异常（含典型「增收不增利」），写入 ground_truth 供评测。

运行：python3 src/generate_data.py
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RNG = np.random.default_rng(20260202)
MONTHS = pd.date_range("2024-01-01", "2025-12-01", freq="MS").strftime("%Y-%m").tolist()

COUNTRIES = {
    "CN": {"name": "中国", "new_car_price": 24.0, "gm_new": 0.095, "gm_service": 0.48,
           "service_ticket": 0.42, "deriv_per_car": 0.52, "rent": 18.0, "personnel": 16.0},
    "DE": {"name": "德国", "new_car_price": 32.0, "gm_new": 0.088, "gm_service": 0.50,
           "service_ticket": 0.58, "deriv_per_car": 0.60, "rent": 24.0, "personnel": 26.0},
    "US": {"name": "美国", "new_car_price": 30.0, "gm_new": 0.082, "gm_service": 0.46,
           "service_ticket": 0.55, "deriv_per_car": 0.68, "rent": 22.0, "personnel": 24.0},
    "UK": {"name": "英国", "new_car_price": 28.0, "gm_new": 0.086, "gm_service": 0.47,
           "service_ticket": 0.50, "deriv_per_car": 0.55, "rent": 20.0, "personnel": 21.0},
    "BR": {"name": "巴西", "new_car_price": 18.0, "gm_new": 0.105, "gm_service": 0.44,
           "service_ticket": 0.30, "deriv_per_car": 0.36, "rent": 11.0, "personnel": 11.0},
    "AU": {"name": "澳大利亚", "new_car_price": 27.0, "gm_new": 0.090, "gm_service": 0.48,
           "service_ticket": 0.48, "deriv_per_car": 0.54, "rent": 17.0, "personnel": 18.0},
}
STORES = [
    ("CN-SH01", "CN", "上海旗舰店", False, 88.0, 1.000),
    ("CN-CQ02", "CN", "重庆万象店", True, 46.0, 1.006),
    ("DE-BE01", "DE", "柏林中心店", True, 52.0, 1.005),
    ("DE-MU02", "DE", "慕尼黑南店", True, 40.0, 1.005),
    ("US-LA01", "US", "洛杉矶西店", False, 95.0, 1.000),
    ("US-DC02", "US", "华盛顿北店", True, 48.0, 1.006),
    ("UK-LO01", "UK", "伦敦桥店", False, 68.0, 1.000),
    ("UK-MN02", "UK", "曼彻斯特店", True, 38.0, 1.005),
    ("BR-SP01", "BR", "圣保罗店", False, 80.0, 1.000),
    ("BR-RJ02", "BR", "里约海湾店", True, 44.0, 1.007),
    ("AU-SY01", "AU", "悉尼北岸店", True, 48.0, 1.006),
    ("AU-ME02", "AU", "墨尔本东区店", True, 36.0, 1.008),
]
SEGMENTS = ["紧凑型轿车", "中型SUV", "豪华车", "新能源"]
SEGMENT_MIX = [0.30, 0.32, 0.18, 0.20]
SEGMENT_GM_DELTA = [-0.010, 0.005, 0.022, 0.012]
AGE_BUCKETS = ["0-30天", "31-60天", "61-90天", "90天以上"]
SEASONAL = np.array([0.88, 0.82, 0.96, 1.02, 1.06, 1.12, 1.04, 1.05, 1.09, 1.11, 1.24, 1.35])
TAX_RATE = 0.25
UNIT = 10000.0  # 万元 → 元

DETECT_METRICS = [
    "new_car_rev", "new_car_gm_pct", "service_visits", "service_gp",
    "derivative_gp", "total_exp", "op_profit",
]

# 注入异常：(月份, 门店, 作用对象, 乘数, 检测指标, 异常类型, 业务原因)
INJECTED = [
    ("2024-06", "CN-CQ02", "new_volume_and_gm", 1.38, "new_car_gm_pct", "增收不增利", "冲量促销大幅让利（毛利率压缩至 45%），新车销量上升但毛利额反降"),
    ("2024-09", "DE-MU02", "new_gm", 0.62, "new_car_gm_pct", "库龄恶化", "90天以上库存占比抬升，清库折价侵蚀新车毛利"),
    ("2025-02", "UK-MN02", "service_visits", 0.66, "service_visits", "售后下滑", "技师流失导致售后进场台次骤降"),
    ("2025-04", "US-DC02", "deriv_per_car", 0.58, "derivative_gp", "衍生下滑", "金融保险渗透率下降，衍生毛利明显收缩"),
    ("2025-07", "BR-RJ02", "marketing_exp", 1.65, "total_exp", "费用超支", "区域获客补贴集中投放，营销费用大幅超预算"),
    ("2025-11", "AU-ME02", "new_volume", 0.72, "op_profit", "爬坡不及预期", "新店客流爬坡低于初始投资预测，固定费用摊薄不足"),
    ("2025-08", "CN-SH01", "new_volume", 1.10, "op_profit", "温和放量", "批发渠道补库存带来温和增量（用于评测挑战）"),
]

PCT_FIELDS = {"new_car_gm_pct", "service_gm_pct", "derivative_gm_pct", "blended_gm_pct", "margin_of_safety_pct"}
COUNT_FIELDS = {"new_car_volume", "service_visits", "new_car_price", "service_ticket"}


def store_calc(cfg: dict, c: dict, i: int, s: float, noise: bool, mult: dict) -> dict:
    """按驱动计算单店单月损益；noise=False 即预算基线，mult 为注入异常乘数。"""
    n = (lambda sd: 1 + RNG.normal(0, sd)) if noise else (lambda sd: 1.0)
    vol = cfg["base_vol"] * (cfg["trend"] ** i) * s * n(0.025) * mult.get("new_volume", 1.0) * mult.get("new_volume_and_gm", 1.0)
    price = c["new_car_price"] * (1.0012 ** i) * n(0.008)
    gm_new = (c["gm_new"] - (0.035 if cfg["is_loss"] else 0.0)) * n(0.020) * mult.get("new_gm", 1.0) * (0.45 if "new_volume_and_gm" in mult else 1.0)
    visits = (vol * 1.55 + (32.0 if not cfg["is_loss"] else 18.0)) * n(0.025) * mult.get("service_visits", 1.0)
    ticket = c["service_ticket"] * n(0.012)
    gm_srv = c["gm_service"] * n(0.015)
    deriv_pc = c["deriv_per_car"] * (0.78 if cfg["is_loss"] else 1.0) * n(0.020) * mult.get("deriv_per_car", 1.0)
    gm_deriv = 0.68 * n(0.015)

    new_rev = vol * price
    new_cost = new_rev * (1 - gm_new)
    new_gp = new_rev - new_cost
    srv_rev = visits * ticket
    srv_cost = srv_rev * (1 - gm_srv)
    srv_gp = srv_rev - srv_cost
    der_rev = vol * deriv_pc
    der_cost = der_rev * (1 - gm_deriv)
    der_gp = der_rev - der_cost

    personnel = c["personnel"] * (1.40 if cfg["is_loss"] else 1.0) * n(0.012)
    rent = c["rent"] * (1.80 if cfg["is_loss"] else 1.0) * n(0.005)
    marketing = (new_rev * (0.040 if cfg["is_loss"] else 0.020)) * n(0.025) * mult.get("marketing_exp", 1.0)
    finance = new_rev * 0.006 * n(0.010)
    other = (c["rent"] * 0.18 + new_rev * 0.005) * n(0.015)
    total_exp = personnel + rent + marketing + finance + other

    total_rev = new_rev + srv_rev + der_rev
    total_gp = new_gp + srv_gp + der_gp
    op = total_gp - total_exp
    tax = op * TAX_RATE
    net = op - tax
    blended_gm = total_gp / total_rev
    breakeven_rev = total_exp / blended_gm
    return {
        "new_car_volume": vol, "new_car_price": price, "new_car_gm_pct": gm_new,
        "new_car_rev": new_rev, "new_car_cost": new_cost, "new_car_gp": new_gp,
        "service_visits": visits, "service_ticket": ticket, "service_gm_pct": gm_srv,
        "service_rev": srv_rev, "service_cost": srv_cost, "service_gp": srv_gp,
        "derivative_rev": der_rev, "derivative_gm_pct": gm_deriv,
        "derivative_gp": der_gp, "derivative_cost": der_cost,
        "total_rev": total_rev, "total_gp": total_gp,
        "personnel_exp": personnel, "rent_exp": rent, "marketing_exp": marketing,
        "finance_exp": finance, "other_exp": other, "total_exp": total_exp,
        "op_profit": op, "tax": tax, "net_profit": net,
        "blended_gm_pct": blended_gm, "breakeven_rev": breakeven_rev,
        "margin_of_safety_pct": (total_rev - breakeven_rev) / total_rev,
    }


def build() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    pnl_rows, seg_rows, inv_rows, gt_rows = [], [], [], []
    cum_op = {s[0]: 0.0 for s in STORES}
    for i, month in enumerate(MONTHS):
        s = SEASONAL[int(month[-2:]) - 1]
        for sid, cc, sname, is_loss, base_vol, trend in STORES:
            c = COUNTRIES[cc]
            cfg = {"base_vol": base_vol, "trend": trend, "is_loss": is_loss}
            mult = {}
            for m, store, target, factor, acct, atype, reason in INJECTED:
                if m == month and store == sid:
                    mult[target] = factor
                    gt_rows.append({
                        "month": month, "store_id": sid, "country": cc, "detect_metric": acct,
                        "anomaly_type": atype, "injected_multiplier": factor,
                        "business_reason": reason,
                    })

            a = store_calc(cfg, c, i, s, True, mult)
            b = store_calc(cfg, c, i, s, False, {})
            # 初始投资预测（开店时乐观模型）：亏损店按更高销量假设
            plan_cfg = {**cfg, "base_vol": base_vol * (1.18 if is_loss else 1.0)}
            plan = store_calc(plan_cfg, c, i, s, False, {})
            cum_op[sid] += a["op_profit"]
            init_inv = (2400.0 if is_loss else 2000.0) * (c["rent"] / 18.0)

            row = {
                "month": month, "country": cc, "country_name": c["name"],
                "store_id": sid, "store_name": sname, "is_focus_loss": is_loss,
                "initial_investment": round(init_inv * UNIT, 2),
                "initial_plan_op_profit": round(plan["op_profit"] * UNIT, 2),
                "cum_op_profit": round(cum_op[sid] * UNIT, 2),
                "payback_progress_pct": round(cum_op[sid] / init_inv * 100, 2),
            }
            for k, v in a.items():
                row[k] = round(v, 4) if (k in PCT_FIELDS or k in COUNT_FIELDS) else round(v * UNIT, 2)
            for k in ["new_car_rev", "new_car_gm_pct", "service_visits", "service_gp",
                      "derivative_gp", "total_rev", "total_gp", "total_exp", "op_profit"]:
                row[f"budget_{k}"] = round(b[k], 4) if k == "new_car_gm_pct" else (
                    round(b[k], 2) if k == "service_visits" else round(b[k] * UNIT, 2))
            pnl_rows.append(row)

            # 车型段毛利贡献
            seg_gm = [c["gm_new"] + d for d in SEGMENT_GM_DELTA]
            w = np.array(SEGMENT_MIX) * np.array([1 + RNG.normal(0, 0.025) for _ in SEGMENTS])
            w = w / w.sum()
            for seg, share, gm in zip(SEGMENTS, w, seg_gm):
                v = a["new_car_volume"] * share
                if "new_gm" in mult or "new_volume" in mult or "new_volume_and_gm" in mult:
                    gm *= mult.get("new_gm", 1.0) * (0.45 if "new_volume_and_gm" in mult else 1.0)
                rev = v * a["new_car_price"]
                seg_rows.append({
                    "month": month, "store_id": sid, "segment": seg,
                    "volume": round(v, 2), "revenue": round(rev * UNIT, 2),
                    "gross_profit": round(rev * gm * UNIT, 2), "gm_pct": round(gm, 4),
                })

            # 库龄结构
            age_base = np.array([0.46, 0.28, 0.17, 0.09]) if not is_loss else np.array([0.34, 0.27, 0.22, 0.17])
            if month == "2024-09" and sid == "DE-MU02":
                age_base = np.array([0.22, 0.24, 0.24, 0.30])
            inv_units = a["new_car_volume"] * 1.8
            for bucket, share in zip(AGE_BUCKETS, age_base):
                inv_rows.append({
                    "month": month, "store_id": sid, "bucket": bucket,
                    "units": round(inv_units * share, 2),
                    "cost_amount": round(inv_units * share * a["new_car_price"] * (1 - a["new_car_gm_pct"]) * UNIT, 2),
                })
    pnl = pd.DataFrame(pnl_rows)
    seg = pd.DataFrame(seg_rows)
    inv = pd.DataFrame(inv_rows)
    gt = pd.DataFrame(gt_rows)
    # 将 90 天以上库龄占比并入门店月度表，作为异常检测指标之一
    age90 = inv[inv.bucket == "90天以上"].set_index(["month", "store_id"])
    total_units = inv.groupby(["month", "store_id"]).units.sum()
    pnl["age_90plus_pct"] = [
        round(float(age90.loc[(r.month, r.store_id), "units"]) / float(total_units.loc[(r.month, r.store_id)]), 4)
        for _, r in pnl.iterrows()
    ]
    pnl["budget_age_90plus_pct"] = pnl.groupby("store_id").age_90plus_pct.transform("median")
    return pnl, seg, inv, gt


def main() -> None:
    pnl, seg, inv, gt = build()
    pnl.to_csv(ROOT / "data/raw/store_monthly_pnl.csv", index=False, encoding="utf-8-sig")
    seg.to_csv(ROOT / "data/raw/model_segment_gp.csv", index=False, encoding="utf-8-sig")
    inv.to_csv(ROOT / "data/raw/inventory_age.csv", index=False, encoding="utf-8-sig")
    gt.to_csv(ROOT / "data/ground_truth/injected_anomalies.csv", index=False, encoding="utf-8-sig")
    (ROOT / "data/README.md").write_text(
        "# 数据说明（合成演示数据）\n\n"
        "- `raw/store_monthly_pnl.csv`：6 国 × 12 门店 × 24 月（288 行），含新车/售后/衍生/费用四大板块、"
        "预算基线、盈亏平衡点、初始投资预测与回本进度。\n"
        "- `raw/model_segment_gp.csv`：车型段毛利贡献（4 个细分市场）。\n"
        "- `raw/inventory_age.csv`：库龄结构（0-30 / 31-60 / 61-90 / 90天以上）。\n"
        "- `ground_truth/injected_anomalies.csv`：7 个人工注入异常，用于评测。\n\n"
        f"检测指标：{', '.join(DETECT_METRICS)}\n\n"
        "金额统一折算为人民币元，便于跨国合并。\n",
        encoding="utf-8",
    )
    print(json.dumps({
        "store_rows": len(pnl), "stores": pnl.store_id.nunique(), "countries": pnl.country.nunique(),
        "focus_loss_stores": pnl[pnl.is_focus_loss].store_id.nunique(),
        "injected_anomalies": len(gt),
        "focus_loss_stores_negative_op_2025_12": int(((pnl.month == "2025-12") & pnl.is_focus_loss & (pnl.op_profit < 0)).sum()),
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
