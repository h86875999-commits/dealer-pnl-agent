"""
Step 3: 评测——事件级/指标级 Precision·Recall、Top5 命中率、三级闭合、报告溯源

运行：python3 src/evaluate.py
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def prf(truth: set, pred: set) -> dict:
    tp = len(truth & pred)
    p = tp / max(len(pred), 1)
    r = tp / max(len(truth), 1)
    return {"tp": tp, "precision": round(p, 4), "recall": round(r, 4),
            "f1": round(2 * p * r / max(p + r, 1e-9), 4),
            "false_positive": sorted([str(x) for x in pred - truth]),
            "false_negative": sorted([str(x) for x in truth - pred])}


def main() -> None:
    gt = pd.read_csv(ROOT / "data/ground_truth/injected_anomalies.csv")
    det = pd.read_csv(ROOT / "output/anomalies_all.csv")
    top5 = pd.read_csv(ROOT / "output/top_anomalies.csv")
    result = json.loads((ROOT / "output/analysis_result.json").read_text(encoding="utf-8"))
    check = json.loads((ROOT / "output/hallucination_check.json").read_text(encoding="utf-8"))

    gt_event = set(zip(gt.month, gt.store_id))
    det_event = set(zip(det.month, det.store_id))
    top_event = set(zip(top5.month, top5.store_id))
    event = prf(gt_event, det_event)
    gt_metric = set(zip(gt.month, gt.store_id, gt.detect_metric))
    det_metric = set(zip(det.month, det.store_id, det.metric))
    metric = prf(gt_metric, det_metric)

    closure = max(max(abs(a["revenue_closure_error_wan"]), abs(a["gp_closure_error_wan"]),
                      abs(a["op_closure_error_wan"])) for a in result["attribution"])
    summary = {
        "injected_events": len(gt_event),
        "event_level": event,
        "metric_level": metric,
        "top5_event_hit_rate": round(len(gt_event & top_event) / max(len(gt_event), 1), 4),
        "max_three_level_closure_error_wan": closure,
        "scenario_stores": len(result["scenario"]["stores"]),
        "decision_counts": result["scenario"]["decision_counts"],
        "report_mode": check["mode"],
        "report_traceability_hit_rate": check["traceability_hit_rate"],
        "report_unverified_numbers": check["unverified_numbers"],
    }
    out = ROOT / "output"
    (out / "evaluation.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    dc = result["scenario"]["decision_counts"]
    md = ["# 评测结果", "", "| 指标 | 数值 |", "|---|---:|",
          f"| 注入业务异常事件 | {summary['injected_events']} |",
          f"| 事件级 Precision / Recall / F1 | {event['precision']:.0%} / {event['recall']:.0%} / {event['f1']:.0%} |",
          f"| 指标级 Precision / Recall / F1 | {metric['precision']:.0%} / {metric['recall']:.0%} / {metric['f1']:.0%} |",
          f"| Top5 事件命中率 | {summary['top5_event_hit_rate']:.0%} |",
          f"| 三级拆解最大闭合误差 | {closure:.2f} 万元 |",
          f"| 情景测算覆盖门店 | {summary['scenario_stores']} 家（经营调整 {dc['经营调整']} / 规模收缩 {dc['规模收缩']} / 关停评估 {dc['关停评估']}） |",
          f"| 报告数字溯源命中率 | {check['traceability_hit_rate']:.0%}（{check['mode']}） |",
          "", f"- 事件级误报：{event['false_positive'] or '无'}",
          f"- 事件级漏报：{event['false_negative'] or '无'}"]
    (out / "evaluation.md").write_text("\n".join(md), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
