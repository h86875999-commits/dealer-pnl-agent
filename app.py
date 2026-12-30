"""
Streamlit 交互式 Demo：汽车经销商多国门店经营异常监测与归因 Agent

设计原则（也是面试要讲的主线）：
  1. 数字由确定性代码算（MAD 检测 / 三级连环替代 / 情景测算），LLM 只负责表达；
  2. LLM 只消费带 source 的结构化 JSON，报告里每个数字都能回查 evidence；
  3. 页面上的每次筛选、调参、拖动假设，都是真实重算，不是预录动画。

本地运行：streamlit run app.py
"""

from __future__ import annotations

import html
import json
import math
import os
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from analyze import (  # noqa: E402
    DEFAULT_SCENARIO, METRIC_LABEL, TOP_N, build_result, detect,
    scenario_matrix, three_level_attribution, wan,
)
from report import SYSTEM_PROMPT, call_llm, template_report, verify_numbers  # noqa: E402

# ---------------------------------------------------------------- 视觉常量
RED = "#d64545"        # 正向 / 增加（中式财务惯用：红涨绿跌）
GREEN = "#2f8f6b"      # 负向 / 减少
BLUE = "#2f5fde"
AMBER = "#c9821c"
PURPLE = "#6b46c1"
INK = "#16202f"
MUTED = "#69768a"

st.set_page_config(
    page_title="门店经营异常监测与归因 Agent",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="auto",
)

CSS = """
<style>
.block-container {padding-top: 3.6rem; padding-bottom: 3rem; max-width: 1320px;}
header[data-testid="stHeader"] {background: transparent;}
.hero-title {font-size: 30px; font-weight: 800; color: #101828; letter-spacing: -0.01em; margin: 0;}
.hero-sub {color: #5a6678; font-size: 14px; margin-top: 6px; line-height: 1.6;}
.hero-tags {margin-top: 10px;}
.tag {display: inline-block; background: #eef3ff; color: #2f4fae; font-size: 12px;
      padding: 3px 10px; border-radius: 999px; margin-right: 6px; font-weight: 600;}
.kpi {background: #fff; border: 1px solid #e4e9f2; border-radius: 14px; padding: 14px 16px;
      box-shadow: 0 1px 2px rgba(16,24,40,.04); height: 100%;}
.kpi .lab {font-size: 12px; color: #69768a;}
.kpi .val {font-size: 26px; font-weight: 800; line-height: 1.3; margin-top: 2px;}
.kpi .sub {font-size: 12px; color: #8a95a8; margin-top: 2px;}
.badge {display: inline-block; padding: 2px 9px; border-radius: 999px; font-size: 11px;
        font-weight: 700; margin-right: 6px;}
.badge.purple {background: #f1eafe; color: #5b3aa8;}
.badge.amber  {background: #fff1dc; color: #965d10;}
.badge.blue   {background: #e8effe; color: #2647a8;}
.badge.green  {background: #e4f4ec; color: #1f6b4f;}
.anom {background: #fff; border: 1px solid #e4e9f2; border-left: 4px solid #2f5fde;
       border-radius: 12px; padding: 14px 18px; margin-bottom: 10px;}
.anom .rank {font-size: 12px; font-weight: 800; color: #2f5fde; letter-spacing: .04em;}
.anom .title {font-size: 17px; font-weight: 800; color: #101828; margin: 2px 0 4px;}
.anom .meta {font-size: 12px; color: #69768a;}
.anom .num {font-size: 22px; font-weight: 800; text-align: right; line-height: 1.25;}
.anom .numlab {font-size: 11px; color: #8a95a8; text-align: right;}
.callout {background: #f4f7ff; border: 1px solid #dbe4fb; border-radius: 12px;
          padding: 12px 16px; font-size: 13px; color: #2c3e63; line-height: 1.7;}
.flow {display: flex; align-items: stretch; gap: 8px; flex-wrap: wrap; margin: 6px 0 2px;}
.flow .box {flex: 1 1 150px; background: #fff; border: 1px solid #e4e9f2; border-radius: 10px;
            padding: 10px 12px;}
.flow .box .t {font-size: 12px; font-weight: 800; color: #2f5fde;}
.flow .box .d {font-size: 12px; color: #5a6678; line-height: 1.5; margin-top: 2px;}
.flow .arr {align-self: center; color: #98a4b8; font-size: 16px;}
[data-testid="stMarkdownContainer"] h1 {font-size: 24px; margin: 0.2rem 0 0.5rem; font-weight: 800;}
[data-testid="stMarkdownContainer"] h2 {font-size: 18px; margin: 1.1rem 0 0.4rem; font-weight: 800;}
[data-testid="stMarkdownContainer"] h3 {font-size: 15px; margin: 0.8rem 0 0.3rem; font-weight: 700;}
[data-testid="stMarkdownContainer"] h1 a, [data-testid="stMarkdownContainer"] h2 a,
[data-testid="stMarkdownContainer"] h3 a {display: none;}
@media (max-width: 760px) {
  .block-container {padding-top: 3.2rem; padding-left: 1rem; padding-right: 1rem;}
  [data-testid="stHorizontalBlock"] {flex-wrap: wrap;}
  [data-testid="stColumn"] {width: 100% !important; flex: 1 1 100% !important; min-width: 100% !important;}
  .hero-title {font-size: 23px;}
  .kpi .val {font-size: 22px;}
}
.footer {color: #98a4b8; font-size: 12px; border-top: 1px solid #e4e9f2;
         margin-top: 28px; padding-top: 12px;}
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)


# ---------------------------------------------------------------- 数据与缓存
@st.cache_data(show_spinner=False)
def load_data():
    pnl = pd.read_csv(ROOT / "data/raw/store_monthly_pnl.csv")
    seg = pd.read_csv(ROOT / "data/raw/model_segment_gp.csv")
    inv = pd.read_csv(ROOT / "data/raw/inventory_age.csv")
    gt = pd.read_csv(ROOT / "data/ground_truth/injected_anomalies.csv")
    return pnl, seg, inv, gt


@st.cache_data(show_spinner=False)
def cached_result(pnl: pd.DataFrame, seg: pd.DataFrame, inv: pd.DataFrame,
                  z: float, mult: float) -> dict:
    return build_result(pnl, seg, inv, z_threshold=z, dev_multiplier=mult)


@st.cache_data(show_spinner=False)
def cached_scenarios(pnl: pd.DataFrame, inv: pd.DataFrame, month: str,
                     params_items: tuple) -> list[dict]:
    return scenario_matrix(pnl, inv, month, params=dict(params_items))


def kpi(label: str, value: str, sub: str = "", tone: str = "ink") -> str:
    palette = {"ink": INK, "red": RED, "green": GREEN, "amber": AMBER, "blue": BLUE}
    color = palette.get(tone, tone)
    return (f'<div class="kpi"><div class="lab">{label}</div>'
            f'<div class="val" style="color:{color}">{value}</div>'
            f'<div class="sub">{sub}</div></div>')


def unit_of(metric: str) -> str:
    if metric in ("new_car_gm_pct", "age_90plus_pct"):
        return "pp"
    if metric == "op_profit":
        return "% 收入"
    return "%"


def sign_color(v: float) -> str:
    return RED if v >= 0 else GREEN


def get_secret(key: str):
    try:
        return st.secrets.get(key)
    except Exception:
        return None


def base_layout(fig: go.Figure, height: int = 320) -> go.Figure:
    fig.update_layout(
        height=height, margin=dict(l=8, r=8, t=34, b=8),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(size=12, color=INK),
        title_font=dict(size=14, color=INK), title_x=0.01,
        legend=dict(orientation="h", yanchor="bottom", y=1.0, x=0, font=dict(size=11)),
        hoverlabel=dict(bgcolor="white", font_size=12),
    )
    return fig


def waterfall(names: list[str], values: list[float], total: float, total_name: str,
              title: str, start: float | None = None, note: str = "") -> go.Figure:
    if start is None:
        measure = ["relative"] * len(names) + ["total"]
        x = names + [total_name]
        y = values + [total]
    else:
        measure = ["absolute"] + ["relative"] * len(names) + ["total"]
        x = [total_name] + names + ["营业利润变动"]
        y = [start] + values + [total]
        total_name = "营业利润变动"
    labels = [f"{v:+,.2f}" for v in values] + [f"{total:,.2f}"]
    if start is not None:
        labels = [f"{start:,.2f}"] + labels
    fig = go.Figure(go.Waterfall(
        orientation="v", measure=measure, x=x, y=y, text=labels,
        textposition="outside", textfont=dict(size=11),
        connector=dict(line=dict(color="#c3ccdb", width=1)),
        increasing=dict(marker=dict(color=RED)),
        decreasing=dict(marker=dict(color=GREEN)),
        totals=dict(marker=dict(color=BLUE)),
        hovertemplate="%{x}<br>%{y:+.2f} 万元<extra></extra>",
    ))
    base_layout(fig, 330)
    fig.update_layout(title=title, showlegend=False, yaxis=dict(title="万元", zeroline=True,
                      zerolinecolor="#d5dce8", gridcolor="#eef2f7"),
                      xaxis=dict(tickangle=-28, tickfont=dict(size=10)))
    if note:
        fig.add_annotation(text=note, xref="paper", yref="paper", x=1, y=1.03,
                           showarrow=False, font=dict(size=10, color=MUTED), xanchor="right")
    return fig


# ---------------------------------------------------------------- 加载与侧边栏
pnl, seg, inv, gt = load_data()
months_all = sorted(pnl.month.unique())
countries_all = list(dict.fromkeys(pnl.country_name))
latest_month = months_all[-1]

with st.sidebar:
    st.markdown("### 展示范围")
    sel_countries = st.multiselect("国家", countries_all, default=countries_all)
    pool = pnl[pnl.country_name.isin(sel_countries)]
    store_options = list(dict.fromkeys(pool.store_name))
    sel_stores = st.multiselect("门店（留空 = 全部门店）", store_options, default=[])
    store_type = st.radio("门店类型", ["全部", "重点亏损店", "成熟店"], horizontal=True)
    st.divider()
    st.markdown("### 检测参数")
    z_thr = st.slider("稳健 z 值阈值", 2.2, 5.0, 3.2, 0.1,
                      help="z = |偏离 - 分组中位数| / (1.4826 × MAD)，越大越严")
    dev_mult = st.slider("最小偏差阈值系数", 0.5, 2.0, 1.0, 0.05,
                         help="对「利润/毛利率 1.6%、其他 9%」的绝对偏差门槛整体缩放")
    st.caption("MAD 波动尺度在全量面板上估计；筛选只切换展示视角，不改变统计基线，避免小样本把基线带偏。")

result = cached_result(pnl, seg, inv, float(z_thr), float(dev_mult))
scored, params = detect(pnl, z_threshold=float(z_thr), dev_multiplier=float(dev_mult))
# cached_result 与 detect 分开缓存，这里直接复用同参重算开销极小（约 0.1s）

# ---- 展示范围过滤（只影响视图，不影响 MAD 基线）
scope_mask = scored.country.isin(sel_countries)  # scored.country 存的是国家名
if sel_stores:
    scope_mask &= scored.store_name.isin(sel_stores)
if store_type == "重点亏损店":
    scope_mask &= scored.is_focus_loss
elif store_type == "成熟店":
    scope_mask &= ~scored.is_focus_loss
view = scored[scope_mask].copy()

anoms_all = result["detection"]["anomalies_all"]


def in_scope(row: dict) -> bool:
    if row["country"] not in set(sel_countries):
        return False
    if sel_stores and row["store_name"] not in sel_stores:
        return False
    if store_type == "重点亏损店" and not row["is_focus_loss"]:
        return False
    if store_type == "成熟店" and row["is_focus_loss"]:
        return False
    return True


view_anoms = [a for a in anoms_all if in_scope(a)]
view_top5 = []
seen_events = set()
for a in view_anoms:
    key = (a["month"], a["store_id"])
    if key in seen_events:
        continue
    seen_events.add(key)
    view_top5.append(a)
    if len(view_top5) >= TOP_N:
        break
event_count = len(seen_events)

with st.sidebar:
    st.divider()
    st.markdown("### 当前口径")
    st.markdown(
        f'<div class="callout">筛选范围内共 <b>{len(view.store_id.unique())}</b> 家门店、'
        f'<b>{view.month.nunique()}</b> 个月份；检出指标级异动 <b>{len(view_anoms)}</b> 条、'
        f'事件 <b>{event_count}</b> 个。<br>报告页始终为集团全口径，保证对外口径一致。</div>',
        unsafe_allow_html=True)
    st.divider()
    st.caption("合成演示数据，结构与真实经销集团月度经营报表一致。")
    st.caption("确定性计算 → 结构化 JSON → LLM 表达 → 数字溯源校验")

# ---------------------------------------------------------------- 页头
st.markdown(
    '<div class="hero-title">门店经营异常监测与归因 Agent</div>'
    '<div class="hero-sub">6 国 × 12 门店损益表 → MAD 稳健异常检测 → Top5 异动打分 → '
    '「营收-毛利-净利」三级连环替代 → 8 家亏损门店情景测算 → AI 诊断报告（数字可溯源）</div>'
    '<div class="hero-tags"><span class="tag">确定性计算</span><span class="tag">LLM 仅负责表达</span>'
    '<span class="tag">零幻觉校验</span><span class="tag">交互式重算</span></div>',
    unsafe_allow_html=True)
st.write("")

tab_overview, tab_top5, tab_attr, tab_scene, tab_report, tab_eval = st.tabs(
    ["① 经营总览", "② Top5 异动", "③ 三级拆解", "④ 情景测算", "⑤ AI 诊断报告", "⑥ 可信度评测"])

# ================================================================ ① 总览
with tab_overview:
    top1 = view_top5[0] if view_top5 else None
    latest_rows = pnl[pnl.month == latest_month]
    loss_scope = latest_rows[latest_rows.country_name.isin(sel_countries)]
    if sel_stores:
        loss_scope = loss_scope[loss_scope.store_name.isin(sel_stores)]
    if store_type == "重点亏损店":
        loss_scope = loss_scope[loss_scope.is_focus_loss]
    elif store_type == "成熟店":
        loss_scope = loss_scope[~loss_scope.is_focus_loss]
    loss_now = int(loss_scope[loss_scope.is_focus_loss & (loss_scope.op_profit < 0)].shape[0])
    c1, c2, c3, c4 = st.columns(4)
    c1.markdown(kpi("覆盖范围", f"{len(view.store_id.unique())} 店 / {view.country.nunique()} 国",
                    f"{view.month.nunique()} 个月 · 数据截至 {latest_month}"), unsafe_allow_html=True)
    c2.markdown(kpi("当前检出", f"{event_count} 个事件",
                    f"{len(view_anoms)} 条指标级异动（z ≥ {z_thr:.1f}）", "blue"), unsafe_allow_html=True)
    c3.markdown(kpi("当月亏损门店", f"{loss_now} 家",
                    f"8 家重点亏损店中 · {latest_month} 利润为负", "amber"), unsafe_allow_html=True)
    if top1:
        c4.markdown(kpi("最高优先级异动", f"{top1['store_name']}",
                        f"{top1['month']}｜{top1['metric_label']} "
                        f"{top1['deviation_pct']:+.1f}{unit_of(top1['metric'])}｜综合分 {top1['score']:.1f}",
                        "red"), unsafe_allow_html=True)
    else:
        c4.markdown(kpi("最高优先级异动", "无", "当前筛选与阈值下无显著异动"), unsafe_allow_html=True)
    st.write("")

    left, right = st.columns([1.75, 1])
    with left:
        with st.container(border=True):
            head_l, head_r = st.columns([3, 1.15])
            head_l.markdown("**门店 × 月份 异常热力图**　"
                            "<span style='color:#8a95a8;font-size:12px'>颜色越深 = 偏离预算越异常；★ 为 Top5</span>",
                            unsafe_allow_html=True)
            view_mode = head_r.selectbox(
                "视图", ["综合（最大 z 值）"] + [METRIC_LABEL[m] for m in METRIC_LABEL],
                label_visibility="collapsed", key="heat_view")
            metric_pick = None if view_mode.startswith("综合") else \
                [k for k, v in METRIC_LABEL.items() if v == view_mode][0]

            store_ids = [s for s in dict.fromkeys(pnl.store_id) if s in set(view.store_id)]
            labels, zmat, hmat = [], [], []
            top_keys = {(a["month"], a["store_id"]) for a in view_top5}
            for sid in store_ids:
                sub_all = view[view.store_id == sid]
                label = f"{sub_all.country.iloc[0]} · {sub_all.store_name.iloc[0]}"
                labels.append(label)
                zrow, hrow = [], []
                for m in months_all:
                    cell = sub_all[sub_all.month == m]
                    if cell.empty:
                        zrow.append(np.nan); hrow.append("无数据"); continue
                    if metric_pick:
                        row = cell[cell.metric == metric_pick].iloc[0]
                        hrow.append(
                            f"{label}｜{m}<br>指标：{row.metric_label}<br>"
                            f"偏离预算 {row.dev_pct:+.1f}{unit_of(metric_pick)}｜z = {row.z_score:.1f}"
                            + ("<br><b>★ Top5 异动</b>" if (m, sid) in top_keys and row.is_anomaly else ""))
                        zrow.append(row.z_score if row.is_anomaly else min(row.z_score * 0.3, 1.8))
                    else:
                        row = cell.sort_values("z_score", ascending=False).iloc[0]
                        n_anom = int(cell.is_anomaly.sum())
                        stars = "★ " if (m, sid) in top_keys else ""
                        hrow.append(
                            f"{stars}{label}｜{m}<br>最异常指标：{row.metric_label} "
                            f"{row.dev_pct:+.1f}{unit_of(row.metric)}（z = {row.z_score:.1f}）<br>"
                            f"异常指标 {n_anom} 个")
                        zrow.append(cell.z_score.max() if n_anom else min(cell.z_score.max() * 0.3, 1.8))
                zmat.append(zrow); hmat.append(hrow)

            zarr = np.array(zmat, dtype=float)
            vmax = float(np.nanmax(zarr)) if np.isfinite(zarr).any() else 8.0
            fig = go.Figure(go.Heatmap(
                z=zarr, x=months_all, y=labels, customdata=hmat,
                hovertemplate="%{customdata}<extra></extra>",
                colorscale=[[0, "#f7faff"], [0.25, "#e3ecff"], [0.55, "#ffd9a0"],
                            [0.8, "#f08a4b"], [1, "#c7332f"]],
                zmin=0, zmax=max(6.0, math.ceil(vmax)),
                colorbar=dict(title="z 值", thickness=10, len=0.9, outlinewidth=0),
                xgap=2, ygap=2,
            ))
            # 叠加 Top5 星标
            if view_top5:
                xs, ys = [], []
                for a in view_top5:
                    if a["store_id"] in store_ids:
                        idx = store_ids.index(a["store_id"])
                        xs.append(a["month"]); ys.append(labels[idx])
                fig.add_trace(go.Scatter(
                    x=xs, y=ys, mode="markers",
                    marker=dict(symbol="star", size=13, color="white",
                                line=dict(width=1.4, color=INK)),
                    hoverinfo="skip", showlegend=False, cliponaxis=False,
                ))
            base_layout(fig, 560)
            fig.update_layout(margin=dict(l=8, r=8, t=8, b=8), showlegend=False,
                              xaxis=dict(tickmode="array", tickvals=months_all[::3],
                                         ticktext=months_all[::3], tickangle=-40,
                                         tickfont=dict(size=10), gridcolor="rgba(0,0,0,0)", title=None),
                              yaxis=dict(autorange="reversed", tickfont=dict(size=11),
                                         title=None, gridcolor="rgba(0,0,0,0)"))
            st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})

    with right:
        with st.container(border=True):
            st.markdown(f"**8 家重点亏损店 · {latest_month} 营业利润（万元）**")
            loss = latest_rows[latest_rows.is_focus_loss].sort_values("op_profit")
            fig2 = go.Figure(go.Bar(
                x=[v / 10000 for v in loss.op_profit],
                y=[f"{c} {n}" for c, n in zip(loss.country, loss.store_name)],
                orientation="h",
                marker_color=[GREEN if v < 0 else RED for v in loss.op_profit],
                text=[f"{v / 10000:+.1f}" for v in loss.op_profit],
                textposition="outside", textfont=dict(size=10, color=INK), cliponaxis=False,
                hovertemplate="%{y}<br>营业利润 %{x:+.2f} 万元<extra></extra>",
            ))
            base_layout(fig2, 262)
            fig2.update_layout(margin=dict(l=96, r=34, t=6, b=6), showlegend=False,
                               xaxis=dict(title=None, zeroline=True, zerolinecolor="#c9d2e0",
                                          gridcolor="#eef2f7", tickfont=dict(size=10)),
                               yaxis=dict(title=None, tickfont=dict(size=10), autorange="reversed"))
            st.plotly_chart(fig2, width="stretch", config={"displayModeBar": False})
        with st.container(border=True):
            st.markdown("**异常指标分布（当前筛选范围）**")
            if view_anoms:
                vc = pd.Series([a["metric_label"] for a in view_anoms]).value_counts()
                fig3 = go.Figure(go.Bar(
                    x=vc.values[::-1], y=vc.index[::-1], orientation="h",
                    marker_color=AMBER, text=vc.values[::-1], textposition="outside",
                    hovertemplate="%{y}：%{x} 条<extra></extra>",
                ))
                base_layout(fig3, 230)
                fig3.update_layout(margin=dict(l=8, r=28, t=6, b=6), showlegend=False,
                                   xaxis=dict(title=None, dtick=1, gridcolor="#eef2f7"),
                                   yaxis=dict(title=None, tickfont=dict(size=11)))
                st.plotly_chart(fig3, width="stretch", config={"displayModeBar": False})
            else:
                st.caption("当前条件下无异常，试着调低 z 值阈值。")
            st.caption(f"基线：{params['signal']}；尺度：1.4826×MAD，按亏损店/成熟店分组")

# ================================================================ ② Top5
with tab_top5:
    st.caption("Top5 按「门店 × 月份」去重，取综合分最高的 5 个异常事件；综合分 = "
               "0.45×z 值 + 0.25×利润影响分位 + 0.15×偏差分位 + 0.15×优先级（增收不增利 / 重点亏损店）")
    if not view_top5:
        st.info("当前筛选与阈值下没有检出异动，可在左侧调低 z 值阈值。")
    for i, a in enumerate(view_top5, 1):
        tags = []
        if a["revenue_up_profit_down"]:
            tags.append('<span class="badge purple">增收不增利</span>')
        if a["is_focus_loss"]:
            tags.append('<span class="badge amber">重点亏损店</span>')
        if a["metric"] == "op_profit":
            tags.append('<span class="badge blue">利润口径</span>')
        left, mid, right = st.columns([3.1, 1.35, 1.25])
        with left:
            st.markdown(
                f'<div class="anom" style="border-left-color:{BLUE if i == 1 else "#c3ccdb"}">'
                f'<div class="rank">TOP {i} · 综合分 {a["score"]:.1f} · z = {a["z_score"]:.1f}</div>'
                f'<div class="title">{a["month"]} · {a["country"]} {html.escape(a["store_name"])} · '
                f'{a["metric_label"]}</div>'
                f'<div class="meta">{"".join(tags)}<span style="color:#8a95a8">source: {a["source"]}</span></div>'
                f'</div>', unsafe_allow_html=True)
        with mid:
            dv = a["deviation_pct"]
            st.markdown(
                f'<div style="padding-top:12px;text-align:right">'
                f'<div class="num" style="color:{sign_color(dv)}">{dv:+.1f}{unit_of(a["metric"])}</div>'
                f'<div class="numlab">偏离预算</div></div>', unsafe_allow_html=True)
        with right:
            imp = a["profit_impact_wan"]
            st.markdown(
                f'<div style="padding-top:12px;text-align:right">'
                f'<div class="num" style="color:{sign_color(imp)}">{imp:+.2f}</div>'
                f'<div class="numlab">利润影响（万元）</div></div>', unsafe_allow_html=True)
        with st.expander("查看证据链（实际 vs 预算）"):
            row = scored[(scored.month == a["month"]) & (scored.store_id == a["store_id"]) &
                         (scored.metric == a["metric"])].iloc[0]
            e1, e2, e3, e4 = st.columns(4)
            e1.metric("实际值", f"{row.actual:,.2f}")
            e2.metric("预算基线", f"{row.budget:,.2f}")
            e3.metric("偏离", f"{row.dev_pct:+.1f}{unit_of(a['metric'])}")
            e4.metric("稳健 z 值", f"{row.z_score:.1f}")
            st.caption(f"数据来源：`{a['source']}`；利润影响 = 按业务口径折算的对营业利润金额影响，"
                       f"单位万元，用于排序参考而非记账口径。")

    st.divider()
    st.markdown("**筛选范围内全部指标级异动**")
    if view_anoms:
        df_show = pd.DataFrame(view_anoms)[
            ["month", "country", "store_name", "metric_label", "deviation_pct",
             "profit_impact_wan", "z_score", "score", "is_focus_loss", "revenue_up_profit_down"]
        ].rename(columns={
            "month": "月份", "country": "国家", "store_name": "门店", "metric_label": "异动指标",
            "deviation_pct": "偏离%", "profit_impact_wan": "利润影响(万元)", "z_score": "z 值",
            "score": "综合分", "is_focus_loss": "重点亏损店", "revenue_up_profit_down": "增收不增利"})
        st.dataframe(
            df_show, hide_index=True, width="stretch", height=min(420, 38 * len(df_show) + 40),
            column_config={
                "偏离%": st.column_config.NumberColumn(format="%+.1f"),
                "利润影响(万元)": st.column_config.NumberColumn(format="%+.2f"),
                "综合分": st.column_config.ProgressColumn(min_value=0, max_value=100, format="%.1f"),
            })
        st.download_button("下载异动明细 CSV", df_show.to_csv(index=False).encode("utf-8-sig"),
                           file_name="anomalies_scope.csv", mime="text/csv")

    inc = result["detection"]["revenue_up_profit_down"]
    if inc:
        st.markdown("**营收增长但利润下滑（增收不增利）识别**")
        st.dataframe(pd.DataFrame(inc).rename(columns={
            "month": "月份", "store_id": "门店ID", "store_name": "门店", "country": "国家",
            "revenue_dev_pct": "收入偏离%", "gp_dev_pct": "毛利偏离%", "op_profit_wan": "营业利润(万元)"}),
            hide_index=True, width="stretch")
        st.caption("识别规则：收入高于预算 5% 以上，且毛利低于预算 3% 或营业利润低于预算 10% —— "
                   "典型「冲量让利」形态，下一步到③看是哪个环节吃掉了利润。")

# ================================================================ ③ 三级拆解
with tab_attr:
    attr_pool = []
    seen = set()
    # 候选事件：优先增收不增利，其次按综合分排序的异常事件
    for x in result["detection"]["revenue_up_profit_down"]:
        key = (x["month"], x["store_id"])
        if key not in seen:
            seen.add(key)
            attr_pool.append((key, f"{x['month']} · {x['country']} {x['store_name']} · 增收不增利"))
    for a in result["detection"]["anomalies_all"]:
        key = (a["month"], a["store_id"])
        if key not in seen and key[0] != months_all[0]:
            seen.add(key)
            attr_pool.append((key, f"{a['month']} · {a['country']} {a['store_name']} · {a['metric_label']} {a['deviation_pct']:+.1f}%"))

    labels_pool = [lb for _, lb in attr_pool]
    pick = st.selectbox("选择要拆解的门店月份（默认是简历招牌场景：2024-06 重庆万象店 增收不增利）",
                        labels_pool, index=0)
    attr_month, attr_store = attr_pool[labels_pool.index(pick)][0]
    at = three_level_attribution(attr_month, attr_store, pnl, seg, inv)

    st.markdown(
        f'<div class="callout">拆解对象：<b>{at["month"]} {at["country"]} {at["store_name"]}</b>，'
        f'对比上月 <b>{at["prev_month"]}</b>。采用固定顺序连环替代：先量后价、先收入后毛利率、'
        f'费用按科目逐项扣减，各层合计严格闭合（最大误差 '
        f'{max(abs(at["revenue_closure_error_wan"]), abs(at["gp_closure_error_wan"]), abs(at["op_closure_error_wan"])):.2f} 万元）。'
        f'<br>售后进场台次 {at["service_visits"]:.0f} 台（环比 {at["service_visits_change_pct"]:+.1f}%）。</div>',
        unsafe_allow_html=True)
    st.write("")

    a1, a2, a3, a4 = st.columns(4)
    a1.markdown(kpi("营收变动", f"{at['revenue_change_wan']:+.2f} 万",
                    f"闭合误差 {abs(at['revenue_closure_error_wan']):.2f}", sign_color(at["revenue_change_wan"])),
                unsafe_allow_html=True)
    a2.markdown(kpi("毛利变动", f"{at['gp_change_wan']:+.2f} 万",
                    f"闭合误差 {abs(at['gp_closure_error_wan']):.2f}", sign_color(at["gp_change_wan"])),
                unsafe_allow_html=True)
    a3.markdown(kpi("营业利润变动", f"{at['op_change_wan']:+.2f} 万",
                    f"闭合误差 {abs(at['op_closure_error_wan']):.2f}", sign_color(at["op_change_wan"])),
                unsafe_allow_html=True)
    a4.markdown(kpi("净利润变动", f"{at['net_change_wan']:+.2f} 万", "按 25% 所得税率折算",
                    sign_color(at["net_change_wan"])), unsafe_allow_html=True)
    st.write("")

    st.plotly_chart(
        waterfall([f["name"] for f in at["revenue_factors"]],
                  [f["amount_wan"] for f in at["revenue_factors"]],
                  at["revenue_change_wan"], "营收变动", "① 营收层：量价拆解（万元）",
                  note="红色 = 正向拉动，绿色 = 负向拖累"),
        width="stretch", config={"displayModeBar": False})

    col_gp, col_op = st.columns(2)
    with col_gp:
        st.plotly_chart(
            waterfall([f["name"] for f in at["gp_factors"]],
                      [f["amount_wan"] for f in at["gp_factors"]],
                      at["gp_change_wan"], "毛利变动", "② 毛利层：收入效应 vs 毛利率效应（万元）"),
            width="stretch", config={"displayModeBar": False})
    with col_op:
        st.plotly_chart(
            waterfall([f["name"] for f in at["exp_factors"]],
                      [f["amount_wan"] for f in at["exp_factors"]],
                      at["op_change_wan"], "营业利润变动", "③ 净利层：毛利到营业利润的费用侵蚀（万元）",
                      start=at["gp_change_wan"]),
            width="stretch", config={"displayModeBar": False})

    c_left, c_right = st.columns(2)
    with c_left:
        with st.container(border=True):
            st.markdown("**车型细分市场毛利贡献**")
            segdf = pd.DataFrame(at["model_segment_gp"]).sort_values("delta_gp_wan")
            fig_seg = go.Figure()
            fig_seg.add_trace(go.Bar(
                x=segdf["delta_gp_wan"], y=segdf["segment"], orientation="h",
                marker_color=[RED if v >= 0 else GREEN for v in segdf["delta_gp_wan"]],
                text=[f"{v:+.1f}" for v in segdf["delta_gp_wan"]], textposition="outside",
                customdata=segdf[["gp_wan", "gm_pct"]].values,
                hovertemplate="%{y}<br>毛利环比 %{x:+.2f} 万元<br>本月毛利 %{customdata[0]:.2f} 万元｜毛利率 %{customdata[1]:.1f}%<extra></extra>",
            ))
            base_layout(fig_seg, 240)
            fig_seg.update_layout(margin=dict(l=8, r=40, t=6, b=6), showlegend=False,
                                  xaxis=dict(title="环比变动（万元）", zeroline=True,
                                             zerolinecolor="#c9d2e0", gridcolor="#eef2f7"),
                                  yaxis=dict(title=None))
            st.plotly_chart(fig_seg, width="stretch", config={"displayModeBar": False})
    with c_right:
        with st.container(border=True):
            st.markdown("**库龄结构（90 天以上占比已纳入检测指标）**")
            buckets = list(at["inventory_age_share_pct"])
            fig_age = go.Figure()
            fig_age.add_trace(go.Bar(
                x=buckets, y=[at["inventory_age_share_pct"][b] for b in buckets],
                marker_color=[AMBER if b == "90天以上" else "#9db4e8" for b in buckets],
                text=[f'{at["inventory_age_share_pct"][b]:.1f}%' for b in buckets],
                textposition="outside",
                customdata=[[at["inventory_age_delta_pp"][b]] for b in buckets],
                hovertemplate="%{x}<br>占比 %{y:.1f}%（较上月 %{customdata[0]:+.1f} pp）<extra></extra>",
            ))
            base_layout(fig_age, 240)
            fig_age.update_layout(margin=dict(l=8, r=8, t=6, b=6), showlegend=False,
                                  xaxis=dict(title=None),
                                  yaxis=dict(title="占比 %", gridcolor="#eef2f7", range=[0, 100]))
            st.plotly_chart(fig_age, width="stretch", config={"displayModeBar": False})
    st.caption("闭环读法（以 2024-06 重庆万象店为例）：营收 +611.96 万，但毛利层被「新车毛利率效应」反向吃掉，"
               "毛利 -8.20 万，再叠加费用与结构性成本，营业利润 -36.86 万 —— 收入增长没有转化为利润，"
               "根因在车型让利与库龄结构，不在「卖得不够多」。")

# ================================================================ ④ 情景测算
with tab_scene:
    st.markdown(
        '<div class="callout">对象：8 家重点亏损门店。三个杠杆可分别理解为 '
        '<b>A 经营调整</b>（提售后/衍生、压营销）、<b>B 规模收缩</b>（压租金人力、收缩销量）、'
        '<b>C 库存清理</b>（折让清 90 天以上库存换现金）。分层规则：A 能转正 → Tier-1 经营调整；'
        '否则 B 亏损收窄到阈值内 → Tier-2 规模收缩；否则 Tier-3 关停评估。</div>',
        unsafe_allow_html=True)
    st.write("")

    with st.expander("调整情景假设（拖动即重算，Tier 分层会随之变化）", expanded=False):
        ca, cb, cc = st.columns(3)
        with ca:
            st.markdown("**A · 经营调整**")
            a_service = st.slider("售后毛利提升", 0.0, 0.30, DEFAULT_SCENARIO["a_service_uplift"], 0.01, key="a_service")
            a_deriv = st.slider("衍生毛利提升", 0.0, 0.25, DEFAULT_SCENARIO["a_deriv_uplift"], 0.01, key="a_deriv")
            a_mkt = st.slider("营销费用压降", 0.0, 0.30, DEFAULT_SCENARIO["a_marketing_cut"], 0.01, key="a_mkt")
        with cb:
            st.markdown("**B · 规模收缩**")
            b_rent = st.slider("租金与人力压降", 0.10, 0.50, DEFAULT_SCENARIO["b_rent_labor_cut"], 0.01, key="b_rent")
            b_new = st.slider("新车毛利保留", 0.80, 1.00, DEFAULT_SCENARIO["b_new_keep"], 0.01, key="b_new")
            b_srv = st.slider("售后与衍生毛利保留", 0.85, 1.00, DEFAULT_SCENARIO["b_service_keep"], 0.01, key="b_srv")
        with cc:
            st.markdown("**C · 库存清理**")
            c_clear = st.slider("90 天以上库存清库比例", 0.0, 1.0, DEFAULT_SCENARIO["c_clear_share"], 0.05, key="c_clear")
            c_disc = st.slider("清库折让率", 0.0, 0.15, DEFAULT_SCENARIO["c_discount"], 0.01, key="c_disc")

    scen_params = {
        **DEFAULT_SCENARIO,
        "a_service_uplift": a_service, "a_deriv_uplift": a_deriv, "a_marketing_cut": a_mkt,
        "b_rent_labor_cut": b_rent, "b_new_keep": b_new,
        "b_service_keep": b_srv, "b_deriv_keep": b_srv,
        "c_clear_share": c_clear, "c_discount": c_disc,
    }

    sc_month = st.selectbox("测算基准月份", months_all[::-1], index=0,
                            help="默认取最新月份；切换可看亏损店在不同月份的兜底空间")
    scenarios = cached_scenarios(pnl, inv, sc_month, tuple(sorted(scen_params.items())))
    counts = {d: sum(x["decision"] == d for x in scenarios) for d in ["经营调整", "规模收缩", "关停评估"]}

    s1, s2, s3, s4 = st.columns(4)
    s1.markdown(kpi("基准合计营业利润", f"{sum(x['base_op_wan'] for x in scenarios):+.1f} 万",
                    f"{len(scenarios)} 家重点亏损店 · {sc_month}", "ink"), unsafe_allow_html=True)
    s2.markdown(kpi("Tier-1 经营调整", f"{counts['经营调整']} 家", "A 方案可转正且安全边际为正", "green"),
                unsafe_allow_html=True)
    s3.markdown(kpi("Tier-2 规模收缩", f"{counts['规模收缩']} 家", "收缩后亏损收窄至可承受区间", "amber"),
                unsafe_allow_html=True)
    s4.markdown(kpi("Tier-3 关停评估", f"{counts['关停评估']} 家", "收缩后仍无法止损", "red"),
                unsafe_allow_html=True)
    st.write("")

    scdf = pd.DataFrame(scenarios)
    tier_order = {"Tier-1": 0, "Tier-2": 1, "Tier-3": 2}
    scdf = scdf.assign(_o=scdf.tier.map(tier_order)).sort_values(["_o", "base_op_wan"]).drop(columns="_o")
    show = scdf[["country", "store_name", "base_op_wan", "breakeven_rev_wan", "margin_of_safety_pct",
                 "plan_a_op_wan", "plan_b_op_wan", "plan_c_op_wan", "plan_c_cash_release_wan",
                 "tier", "decision"]].copy()
    show.insert(0, "建议", show["tier"] + " · " + show["decision"])
    show = show.drop(columns=["tier", "decision"]).rename(columns={
        "country": "国家", "store_name": "门店", "base_op_wan": "基准利润",
        "breakeven_rev_wan": "盈亏平衡收入", "margin_of_safety_pct": "安全边际%",
        "plan_a_op_wan": "A 经营调整", "plan_b_op_wan": "B 规模收缩",
        "plan_c_op_wan": "C 库存清理", "plan_c_cash_release_wan": "C 释放现金"})
    with st.container(border=True):
        st.markdown("**8 家重点亏损店 · 情景测算矩阵（万元）**　"
                    "<span style='color:#8a95a8;font-size:12px'>按 Tier 分层排序；拖动上方假设即重算</span>",
                    unsafe_allow_html=True)
        st.dataframe(show, hide_index=True, width="stretch", height=330, column_config={
            "基准利润": st.column_config.NumberColumn(format="%+.1f"),
            "盈亏平衡收入": st.column_config.NumberColumn(format="%.0f"),
            "安全边际%": st.column_config.NumberColumn(format="%+.1f"),
            "A 经营调整": st.column_config.NumberColumn(format="%+.1f"),
            "B 规模收缩": st.column_config.NumberColumn(format="%+.1f"),
            "C 库存清理": st.column_config.NumberColumn(format="%+.1f"),
            "C 释放现金": st.column_config.NumberColumn(format="%.1f"),
        })
        st.download_button("下载情景测算矩阵 CSV",
                           scdf.to_csv(index=False).encode("utf-8-sig"),
                           file_name=f"scenario_matrix_{sc_month}.csv", mime="text/csv")
        st.caption("安全边际为负 = 实际收入未达盈亏平衡收入；"
                   "C 方案短期压低账面利润，但释放库存占用现金，需结合资金成本评估。")

    with st.container(border=True):
        st.markdown("**三方案 vs 基准：营业利润对照（万元）**")
        names = [f"{r.country} {r.store_name}" for r in scdf.itertuples()]
        fig_sc = go.Figure()
        for col, label, color in [("base_op_wan", "基准", "#8a95a8"),
                                  ("plan_a_op_wan", "A 经营调整", BLUE),
                                  ("plan_b_op_wan", "B 规模收缩", AMBER),
                                  ("plan_c_op_wan", "C 库存清理", PURPLE)]:
            fig_sc.add_trace(go.Bar(name=label, x=names, y=scdf[col], marker_color=color,
                                    hovertemplate="%{x}<br>" + label + " %{y:+.2f} 万元<extra></extra>"))
        fig_sc.add_hline(y=0, line_width=1, line_color="#aab4c5")
        base_layout(fig_sc, 360)
        fig_sc.update_layout(barmode="group", bargap=0.22, bargroupgap=0.06,
                             margin=dict(l=8, r=8, t=30, b=70),
                             xaxis=dict(tickangle=-25, tickfont=dict(size=11), title=None),
                             yaxis=dict(title="营业利润（万元）", gridcolor="#eef2f7", zeroline=False),
                             legend=dict(orientation="h", y=1.08, x=0))
        st.plotly_chart(fig_sc, width="stretch", config={"displayModeBar": False})

# ================================================================ ⑤ AI 报告
with tab_report:
    st.markdown(
        '<div class="callout"><b>架构主张：数字由确定性代码算，语言由 LLM 写。</b>'
        'LLM 看不到原始表，只拿到一份带 <code>source</code> 的结构化 JSON；'
        '生成后的报告再逐数字回查 <code>evidence</code>，未命中的数字直接标为疑似幻觉。</div>',
        unsafe_allow_html=True)
    st.write("")

    with st.expander("接入真实 LLM（可选）· 未配置时自动降级为离线确定性模板"):
        c1, c2, c3 = st.columns([1.8, 1.4, 1.0])
        user_key = c1.text_input("API Key（仅存于当前浏览器会话，不落盘）", type="password",
                                 placeholder="sk-...")
        user_base = c2.text_input("Base URL", value="https://api.openai.com/v1")
        user_model = c3.text_input("Model", value="gpt-4o-mini")
        server_key = get_secret("LLM_API_KEY") or os.getenv("LLM_API_KEY")
        st.caption("部署到 Streamlit Cloud 时请用 Secrets 配置 LLM_API_KEY / LLM_BASE_URL / LLM_MODEL，"
                   "不要把 Key 写进代码（见 DEPLOY.md）。")

    active_key = user_key or server_key
    mode_hint = "将调用真实 LLM 生成" if active_key else "未配置 Key → 使用离线确定性模板（同样经过溯源校验）"
    bcol, hcol = st.columns([1, 2.4])
    gen_clicked = bcol.button("生成经营诊断报告", type="primary", width="stretch")
    hcol.caption(mode_hint + "；报告基于集团全口径 + 当前左侧阈值。")

    payload = {
        "meta": result["meta"],
        "top5": result["detection"]["top5"],
        "revenue_up_profit_down": result["detection"]["revenue_up_profit_down"],
        "attribution": result["attribution"][:1],
        "scenario": result["scenario"],
    }
    if gen_clicked:
        prompt = ("以下是经确定性计算得到的经营分析结果（金额单位：万元），"
                  "请据此撰写报告：\n\n" + json.dumps(payload, ensure_ascii=False, indent=2))
        with st.spinner("LLM 正在撰写报告…" if active_key else "正在生成报告…"):
            llm_text = call_llm(prompt, api_key=active_key, base_url=user_base, model=user_model) \
                if active_key else None
            report_text = llm_text or template_report(result)
            check = verify_numbers(report_text, result)
        st.session_state["report_text"] = report_text
        st.session_state["report_check"] = check
        st.session_state["report_mode"] = ("llm" if llm_text else
                                           ("offline_template" if not active_key else "llm_failed→offline"))
        st.session_state["report_sig"] = (float(z_thr), float(dev_mult))

    report_text = st.session_state.get("report_text")
    if not report_text:
        st.info("点击上方按钮生成报告。无 API Key 也能跑通完整链路：离线模板为确定性生成，"
                "与 LLM 版共用同一份 JSON 与同一套溯源校验。")
    else:
        check = st.session_state["report_check"]
        mode = st.session_state.get("report_mode", "offline_template")
        sig = st.session_state.get("report_sig")
        if sig != (float(z_thr), float(dev_mult)):
            st.warning("左侧检测阈值已变化，当前报告对应的是生成时的口径，重新点击按钮可刷新。")
        m1, m2, m3, m4 = st.columns(4)
        mode_label = {"llm": "真实 LLM", "offline_template": "离线模板"}.get(mode, mode)
        m1.markdown(kpi("生成模式", mode_label, "同一份 JSON / 同一套校验", "blue"), unsafe_allow_html=True)
        m2.markdown(kpi("数字溯源命中率", f"{check['traceability_hit_rate']:.0%}",
                        f"{check['total_numbers']} 个数字逐一回查", "green" if check['traceability_hit_rate'] >= 0.98 else "amber"),
                    unsafe_allow_html=True)
        m3.markdown(kpi("未溯源数字", f"{len(check['unverified_numbers'])} 个",
                        "非 0 即标记疑似幻觉", "green" if not check['unverified_numbers'] else "red"),
                    unsafe_allow_html=True)
        m4.markdown(kpi("报告覆盖", f"{len(result['detection']['top5'])} 个 Top 异动",
                        "三级拆解 + 8 店情景 + 处置建议", "ink"), unsafe_allow_html=True)
        st.write("")
        with st.container(border=True):
            st.markdown(report_text)
        st.download_button("下载报告 Markdown", report_text.encode("utf-8"),
                           file_name="dealer_pnl_report.md", mime="text/markdown")
        if check["unverified_numbers"]:
            st.caption("未溯源数字：" + "、".join(str(x) for x in check["unverified_numbers"]))
        with st.expander("查看发送给 LLM 的载荷（截断）与系统提示词"):
            st.code(json.dumps(payload, ensure_ascii=False, indent=2)[:2600] + "\n…", language="json")
            st.code(SYSTEM_PROMPT, language="text")

# ================================================================ ⑥ 评测
with tab_eval:
    def prf(truth: set, pred: set) -> tuple[float, float, float, int, int, int]:
        tp = len(truth & pred)
        p = tp / max(len(pred), 1)
        r = tp / max(len(truth), 1)
        f1 = 2 * p * r / max(p + r, 1e-9)
        return p, r, f1, tp, len(pred - truth), len(truth - pred)

    det_rows = result["detection"]["anomalies_all"]
    top_rows = result["detection"]["top5"]
    gt_event = set(zip(gt.month, gt.store_id))
    det_event = set((a["month"], a["store_id"]) for a in det_rows)
    top_event = set((a["month"], a["store_id"]) for a in top_rows)
    ep, er, ef1, etp, efp, efn = prf(gt_event, det_event)
    gt_metric = set(zip(gt.month, gt.store_id, gt.detect_metric))
    det_metric = set((a["month"], a["store_id"], a["metric"]) for a in det_rows)
    mp, mr, mf1, mtp, mfp, mfn = prf(gt_metric, det_metric)
    top_hit = len(gt_event & top_event) / max(len(gt_event), 1)
    closure = max(max(abs(a["revenue_closure_error_wan"]), abs(a["gp_closure_error_wan"]),
                      abs(a["op_closure_error_wan"])) for a in result["attribution"])
    check_live = st.session_state.get("report_check")
    if check_live:
        trace_rate, trace_note = check_live["traceability_hit_rate"], "当前会话生成的报告"
    else:
        baseline = ROOT / "output/evaluation.json"
        if baseline.exists():
            b = json.loads(baseline.read_text(encoding="utf-8"))
            trace_rate, trace_note = b["report_traceability_hit_rate"], "基线报告（output/evaluation.json）"
        else:
            trace_rate, trace_note = None, "尚未生成报告"

    e1, e2, e3, e4, e5 = st.columns(5)
    e1.markdown(kpi("事件级 Precision", f"{ep:.0%}", f"FP {efp} · TP {etp}/{len(det_event)}", "green"), unsafe_allow_html=True)
    e2.markdown(kpi("事件级 Recall", f"{er:.0%}", f"7 个注入事件命中 {etp} 个", "amber" if er < 1 else "green"), unsafe_allow_html=True)
    e3.markdown(kpi("Top5 命中率", f"{top_hit:.0%}", f"{len(gt_event & top_event)}/{len(gt_event)} 个注入事件进 Top5", "blue"), unsafe_allow_html=True)
    e4.markdown(kpi("三级拆解闭合误差", f"{closure:.2f} 万", "纯四舍五入误差，逻辑严格闭合", "green"), unsafe_allow_html=True)
    e5.markdown(kpi("报告溯源命中率", "—" if trace_rate is None else f"{trace_rate:.0%}", trace_note, "green"), unsafe_allow_html=True)
    st.caption(f"随左侧参数实时重算：事件级 F1 = {ef1:.0%}；指标级 Precision {mp:.0%} / Recall {mr:.0%} / F1 {mf1:.0%}"
               f"（TP {mtp}，FP {mfp}，FN {mfn}）。")

    st.divider()
    st.markdown("**注入异常 vs 模型检出（Ground Truth 对照）**")
    det_map = {}
    for a in det_rows:
        det_map.setdefault((a["month"], a["store_id"]), []).append(a["metric_label"])
    rows = []
    for r in gt.itertuples():
        key = (r.month, r.store_id)
        detected = key in det_event
        in_top = key in top_event
        status = "漏报" if not detected else ("命中 · 进 Top5" if in_top else "命中")
        rows.append({
            "月份": r.month, "门店": r.store_id, "异常类型": r.anomaly_type,
            "注入原因": r.business_reason,
            "检出指标": "、".join(det_map.get(key, [])) or "—",
            "Top5": "★" if in_top else "",
            "状态": status,
        })
    cmp = pd.DataFrame(rows)
    st.dataframe(cmp, hide_index=True, width="stretch", height=300, column_config={
        "月份": st.column_config.TextColumn(width="small"),
        "门店": st.column_config.TextColumn(width="small"),
        "异常类型": st.column_config.TextColumn(width="small"),
        "注入原因": st.column_config.TextColumn(width="large"),
        "检出指标": st.column_config.TextColumn(width="medium"),
        "Top5": st.column_config.TextColumn(width="small"),
        "状态": st.column_config.TextColumn(width="small"),
    })

    st.markdown(
        '<div class="callout"><b>为什么主指标是「事件级」而不是「指标级」？</b><br>'
        '一次冲量促销会同时打穿新车毛利率、新车收入、售后与衍生毛利、费用率——指标级评测会把同一件事的连带偏离'
        '记成 5 个误报（如 2024-06 CN-CQ02：只标注 new_car_gm_pct，但同月 new_car_rev / service_gp / total_exp 全部异常，'
        '业务上都是同一事件）。以「门店 × 月份」为事件粒度，Precision 100%、Recall 85.7%；'
        '漏报的 2025-08 CN-SH01（批发补库 +10% 温和放量）是故意保留的边界样本，属于「宁缺毋滥」的阈值取舍，'
        '不掩盖、写进局限里，反而更能说明阈值不是拍脑袋定的。</div>',
        unsafe_allow_html=True)

    with st.expander("方法与局限（面试会追问的点，主动讲）"):
        st.markdown(
            "**为什么 MAD 而不是 3σ**：24 个月 × 8 指标的真实经营数据里，促销、新店爬坡天然制造极端值；"
            "3σ 的均值和标准差会被异常点本身拉大，导致「异常越猛越检不出」。MAD 用中位数与中位绝对偏差，"
            "对离群点稳健（崩溃点 50%）。同时按「重点亏损店 / 成熟店」分组估计尺度，避免把两种波动水平的面板混在一起。\n\n"
            "**为什么营业利润用「占收入比」**：亏损店利润接近 0，用相对预算 % 会得到 -300% 这类爆炸值，"
            "排序完全失真；标准化为「利润偏差 / 总收入」后跨门店可比。\n\n"
            "**为什么用连环替代而不是回归**：回归系数难向业务解释、且共线性让量价贡献不稳定；"
            "连环替代有明确业务口径（量差/价差、收入效应/毛利率效应），每层合计严格闭合，业务方可逐项核对。"
            "代价是交互项归属依赖替代顺序，所以顺序固定写进口径说明。\n\n"
            "**为什么不让 LLM 直接读表**：一是数字不可复现；二是无法审计。确定性代码算数 + LLM 只消费带 source 的 JSON，"
            "再用 evidence 白名单做逐数字溯源校验，把「幻觉」变成可度量指标（命中率 100%）。\n\n"
            "**局限**：合成演示数据；预算为单点基线，未建渠道级同比基线；情景测算为静态敏感性，"
            "未建模需求弹性与竞品反应；LLM 评估目前是规则溯源，缺人评一致性打分。")

    st.markdown("**系统架构：确定性计算 / LLM 表达 分层**")
    st.markdown(
        '<div class="flow">'
        '<div class="box"><div class="t">① 原始数据</div>'
        '<div class="d">store_monthly_pnl / model_segment_gp / inventory_age<br>6 国 × 12 店 × 24 月</div></div>'
        '<div class="arr">→</div>'
        '<div class="box"><div class="t">② 检测与打分</div>'
        '<div class="d">分组 MAD → 稳健 z → 四项加权综合分 → 事件级 Top5</div></div>'
        '<div class="arr">→</div>'
        '<div class="box"><div class="t">③ 归因与情景</div>'
        '<div class="d">营收→毛利→净利 三级连环替代；8 家亏损店 A/B/C 情景与 Tier 分层</div></div>'
        '<div class="arr">→</div>'
        '<div class="box"><div class="t">④ 结构化 JSON</div>'
        '<div class="d">每个数字带 source + evidence 白名单，可复现、可审计</div></div>'
        '<div class="arr">→</div>'
        '<div class="box"><div class="t">⑤ LLM 表达</div>'
        '<div class="d">只消费 JSON，按固定六段式写中文诊断报告（无 Key 降级模板）</div></div>'
        '<div class="arr">→</div>'
        '<div class="box"><div class="t">⑥ 溯源校验</div>'
        '<div class="d">报告数字逐个回查 evidence，未命中标红，命中率入库评测</div></div>'
        '</div>', unsafe_allow_html=True)

st.markdown(
    '<div class="footer">合成演示数据 · 方法可迁移至真实经销集团月报 ｜ '
    'GitHub: github.com/&lt;your-id&gt;/dealer-pnl-agent ｜ Demo: dealer-pnl-agent.streamlit.app</div>',
    unsafe_allow_html=True)
