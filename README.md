# 多国门店经营异常监测与归因 Agent（汽车经销商）

> 把简历里的工作**产品化**：6 国 × 12 门店损益表 → MAD 稳健异常检测 → Top5 打分 →「营收-毛利-净利」三级连环替代 → 8 家亏损门店情景测算 → AI 中文经营诊断报告。
> 核心主张：**数字由确定性代码算，语言由 LLM 写**；LLM 只消费带 `source` 的结构化 JSON，报告可复现、可审计、可溯源。

**在线 Demo**：`https://<your-app>.streamlit.app`（部署方法见 [DEPLOY.md](DEPLOY.md)，约 15 分钟）
**静态秒开版**：`https://<your-id>.github.io/dealer-pnl-agent/`

![总览页](docs/01_overview.png)

## 这个 Demo 解决什么

| 招聘方会问 | 页面里怎么答 |
|---|---|
| 你懂业务吗？ | 6 国 12 店损益表、四大板块、盈亏平衡点、库龄、售后进场台次，全部对得上简历原文 |
| 异常定位准不准？ | 注入 7 个已知异常的评测集：事件级 Precision 100% / Recall 85.7%，漏报样本如实标注 |
| 归因靠谱吗？ | 三层连环替代严格闭合（最大误差 0.02 万元，纯四舍五入），每层驱动因素可逐项核对 |
| AI 会不会瞎编数字？ | 报告 181 个数字逐个回查 `evidence`，溯源命中率 100%，未命中会标红 |
| 是只有 CSV 的作业，还是产品？ | 6 个可交互页签：筛选/调参/换归因对象/拖假设，全部实时重算；可下载 CSV 与报告 |

## 交互页签

| 页签 | 能做什么 |
|---|---|
| ① 经营总览 | 门店 × 月份异常热力图（★=Top5）、8 家亏损店营业利润、异常指标分布；国家/门店/店型筛选与 z 阈值实时重算 |
| ② Top5 异动 | Top5 异常卡片 + 证据链（实际 vs 预算）+ 全部异动明细 +「增收不增利」识别清单 |
| ③ 三级拆解 | 任选门店月份，看营收层 / 毛利层 / 净利层瀑布图、车型毛利贡献、库龄结构、售后进场台次 |
| ④ 情景测算 | 8 家亏损店 A 经营调整 / B 规模收缩 / C 库存清理，7 个假设滑块拖动即重算，Tier 分层随之变化 |
| ⑤ AI 诊断报告 | 离线模板或真实 LLM 一键生成中文报告；显示溯源命中率、未溯源数字、发送给 LLM 的载荷与系统提示词 |
| ⑥ 可信度评测 | 事件级/指标级 P/R/F1、Top5 命中率、闭合误差、Ground Truth 对照表、方法与局限 |

![三级拆解](docs/03_attribution.png)

## 简历能力 → 作品集功能映射

| 简历原文 | 作品集里的对应实现 |
|---|---|
| 负责 6 国门店经营跟踪，定位业绩偏差 | `store_monthly_pnl.csv`：6 国 × 12 门店 × 24 月；热力图逐店逐月看偏差 |
| 损益表拆解新车、售后、衍生、费用四大板块 | 板块级损益 + 综合毛利率 / 盈亏平衡点 / 安全边际 |
| 对比初始投资预测与实际经营结果 | `initial_plan_op_profit` vs `op_profit`、`payback_progress_pct` |
| 增收不增利异动归因 | `revenue_up_profit_down` 显式识别 + 营收→毛利→净利三级拆解 |
| 车型毛利贡献、售后进场台次、库龄结构 | 车型段毛利贡献 / 进场台次与单车产值 / 4 档库龄结构（含 90 天以上占比检测） |
| 8 家重点亏损门店敏感性分析 | `scenario_matrix.csv`：A 经营调整 / B 规模收缩 / C 库存清理 三情景 |
| 分层处置建议 | Tier-1 经营调整 / Tier-2 规模收缩 / Tier-3 关停评估（当前 3 / 2 / 3） |

## 快速运行

```bash
pip install -r requirements.txt
streamlit run app.py            # 打开 http://localhost:8501
python3 run_all.py              # 命令行版全流程，重新生成 output/ 下所有产物
```

可选接入真实 LLM（不配置时自动降级为离线确定性模板，保证无 Key 也能演示）：

```bash
export LLM_API_KEY=sk-xxx
export LLM_BASE_URL=https://api.openai.com/v1
export LLM_MODEL=gpt-4o-mini
python3 src/report.py
```

线上部署请用 Streamlit Secrets，步骤见 [DEPLOY.md](DEPLOY.md)。

## 五步流程

| 步骤 | 脚本 | 产出 | 方法 |
|---|---|---|---|
| Step 0 数据 | `src/generate_data.py` | `data/raw/*.csv` + `ground_truth` | 驱动推导四大板块，注入 7 个已知异常 |
| Step 1 检测归因 | `src/analyze.py` | `analysis_result.json`、`top_anomalies.csv`、`scenario_matrix.csv` | MAD + 加权打分 + 三级拆解 + 情景测算 |
| Step 2 报告 | `src/report.py` | `report.md`、`hallucination_check.json` | LLM/模板 + 数字溯源校验 |
| Step 3 评测 | `src/evaluate.py` | `evaluation.json/.md` | 事件级 P/R/F1、Top5 命中、闭合误差 |
| Step 4 展示 | `src/build_dashboard.py` / `app.py` | `dashboard.html` / 交互式 Web Demo | 热力图 + 瀑布图 + 情景表 + 报告 |

## 关键口径（面试必问）

- **信号口径**：金额/台次用 `(实际−预算)/预算`；**营业利润用 `(实际−预算)/总收入`**（亏损店利润接近 0，用百分比会爆炸）；**毛利率与 90 天以上库龄占比用百分点差**。
- **稳健尺度**：按「重点亏损店 / 成熟店」分组估计 `1.4826 × MAD`，按指标设波动下限；判定 `z ≥ 3.2` 且超最小偏差阈值。
- **打分**：`0.45 × min(z/8,1) + 0.25 × 利润影响分位 + 0.15 × 偏差分位 + 0.15 × 优先级`（增收不增利或重点亏损店加权），按门店 × 月份去重取 Top5。
- **三级拆解**：营收层（量/价/台次/单车产值/衍生）→ 毛利层（收入效应 + 毛利率效应）→ 净利层（毛利 − 五项费用），固定连环替代顺序，逐层严格闭合（当前最大误差 0.02 万元，纯四舍五入）。
- **情景测算**：A 售后 +10% / 衍生 +8% / 营销 −10%；B 租金人力 −35% / 销量 −5%；C 90 天以上库存 6% 折让清库 50%。按「A 打平 → 经营调整；B 接近打平 → 规模收缩；否则 → 关停评估」分层。
- **溯源校验**：抽取报告全部数字回查 `analysis_result.json.evidence`，未命中即疑似幻觉。

## 实测结果（合成数据）

| 指标 | 结果 |
|---|---|
| 注入业务异常事件 | 7 |
| 事件级 Precision / Recall / F1 | 100% / 85.7% / 92.3% |
| Top5 事件命中率 | 71.4% |
| 三级拆解最大闭合误差 | 0.02 万元 |
| 情景测算分层 | 经营调整 3 / 规模收缩 2 / 关停评估 3 |
| 报告数字溯源命中率 | 100%（181 个数字） |

**为什么主指标用事件级**：一个业务事件会同时在多个指标留下指纹（如冲量促销同时打穿毛利率、利润、费用），指标级 Precision 20% 是合理的连带信号而非误报，所以用「门店 × 月份」事件级评测更贴近业务判断。

**漏报分析（写进作品集的加分项）**：`2025-08 上海旗舰店 +10% 温和放量` 未达阈值，属故意设置的边界样本；改进方向是引入同比基线与自适应阈值。

## 下一步

1. 写一篇 1500 字复盘：MAD vs 3σ、为什么利润用收入标准化、三级拆解替代顺序、增收不增利怎么识别、漏报怎么处理；
2. 录 60 秒演示视频（路线见 DEPLOY.md 第 5 节），贴进 README 顶部；
3. 迁移真实数据：换成自家月报的表结构，只改 `src/generate_data.py` 与列名映射，模型与页面不动。

## 目录

```
app.py                Streamlit 交互式 Demo 入口
run_all.py            命令行一键端到端
requirements.txt      云端/本地依赖
DEPLOY.md             部署与简历投放教程（GitHub + Streamlit Cloud + 方案 B）
.streamlit/           主题配置与 secrets 模板
data/raw/             store_monthly_pnl.csv / model_segment_gp.csv / inventory_age.csv
data/ground_truth/    injected_anomalies.csv
src/                  generate_data / analyze / report / evaluate / build_dashboard
docs/                 界面截图 + 静态兜底页
output/               CSV / JSON / Markdown / HTML 产物
```
