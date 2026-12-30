# 数据说明（合成演示数据）

- `raw/store_monthly_pnl.csv`：6 国 × 12 门店 × 24 月（288 行），含新车/售后/衍生/费用四大板块、预算基线、盈亏平衡点、初始投资预测与回本进度。
- `raw/model_segment_gp.csv`：车型段毛利贡献（4 个细分市场）。
- `raw/inventory_age.csv`：库龄结构（0-30 / 31-60 / 61-90 / 90天以上）。
- `ground_truth/injected_anomalies.csv`：7 个人工注入异常，用于评测。

检测指标：new_car_rev, new_car_gm_pct, service_visits, service_gp, derivative_gp, total_exp, op_profit, age_90plus_pct

金额统一折算为人民币元，便于跨国合并。
