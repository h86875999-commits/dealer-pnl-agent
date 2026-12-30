# 把 Demo 部署上线并放进简历第一行

这份文档只做一件事：把 `app.py` 变成**一个 HR 点开就能用的公开链接**（免费，大约 15 分钟）。
按顺序做，不需要服务器、域名或信用卡。

```
本地跑通 → 推到 GitHub → Streamlit Community Cloud 一键部署 → 自定义二级域名 → 写进简历
```

---

## 0. 先确认文件都在

仓库根目录需要这 4 个文件/目录（其余是数据与分析脚本）：

| 文件 | 作用 |
|---|---|
| `app.py` | Streamlit 应用入口，**部署时填的就是这个文件名** |
| `requirements.txt` | 云端构建环境时安装的依赖（streamlit / pandas / numpy / plotly / requests） |
| `.streamlit/config.toml` | 主题色与 headless 配置，让页面不是默认「荧光粉」 |
| `.streamlit/secrets.toml.example` | 可选 LLM Key 的配置模板；**真 Key 永远不要提交到仓库** |

> `docs/` 里放了界面截图和一份自包含的静态页 `docs/index.html`，后面讲「方案 B」时会用到。

## 1. 本地跑通（2 分钟）

```bash
cd dealer-pnl-agent
python3 -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

浏览器会自动打开 `http://localhost:8501`。终端里如果提示 `streamlit: command not found`，用
`python3 -m streamlit run app.py` 等价启动。

**本地自检 5 件事**（上线后也要做一遍）：

1. 侧边栏把「国家」取消到只剩 1 个，热力图和 Top5 是否跟着变；
2. 把「稳健 z 值阈值」拉到 4.5，看检出事件是否减少、评测页 Precision / Recall 是否实时变化；
3. 进「③ 三级拆解」，默认应是 `2024-06 中国 重庆万象店 · 增收不增利`，看三层瀑布图是否都有值；
4. 进「④ 情景测算」，拖「售后毛利提升」滑块，看 A 方案与 Tier 分层是否重算；
5. 进「⑤ AI 诊断报告」点「生成经营诊断报告」，无 Key 时应显示「离线模板」且溯源命中率 100%。

### 可选：本地接真实 LLM

```bash
cp .streamlit/secrets.toml.example .streamlit/secrets.toml
# 编辑 secrets.toml 填入 LLM_API_KEY（OpenAI / DeepSeek / 通义等任何 OpenAI 兼容网关）
streamlit run app.py
```

也可以不配文件，直接在页面「接入真实 LLM（可选）」里临时粘贴 Key；它只存在当前会话。

## 2. 推到 GitHub（3 分钟）

在 GitHub 新建一个 **Public** 仓库，例如 `dealer-pnl-agent`（公开仓库才能免费用 Streamlit Cloud 免费额度）。
本地执行：

```bash
cd dealer-pnl-agent
git init
git add .
git status                 # 确认没有 .venv/、.streamlit/secrets.toml、__pycache__/
git commit -m "feat: dealer P&L anomaly agent with Streamlit demo"
git branch -M main
git remote add origin https://github.com/<your-id>/dealer-pnl-agent.git
git push -u origin main
```

没有本地 git 也可以用网页版 GitHub 的 **Add file → Upload files** 把整个文件夹拖上去（不要拖 `.venv` 和 `secrets.toml`）。

> 习惯用命令行且装了 GitHub CLI：`gh repo create dealer-pnl-agent --public --source=. --push` 一步完成。

## 3. 部署到 Streamlit Community Cloud（5 分钟）

1. 打开 <https://share.streamlit.io>，点 **Sign in**，用 GitHub 授权登录；
2. 点 **Create app**（或 **New app**）→ 选 **Deploy a public app from GitHub**；
3. 按下表填写：

   | 字段 | 填什么 |
   |---|---|
   | Repository | `<your-id>/dealer-pnl-agent` |
   | Branch | `main` |
   | Main file path | `app.py` |
   | App URL | 自定义二级域名，例如 `dealer-pnl-agent` → `dealer-pnl-agent.streamlit.app`（全局唯一，被占用就换一个） |

4. 点 **Advanced settings**（可选）：
   - **Python version**：选 3.11 或 3.12；
   - **Secrets**：若想让线上也能调真 LLM，粘贴下面这段 TOML（不填也能跑，会走离线模板）：

     ```toml
     LLM_API_KEY = "sk-xxxx"
     LLM_BASE_URL = "https://api.openai.com/v1"
     LLM_MODEL = "gpt-4o-mini"
     ```

     ⚠️ 公开 Demo 配上自己的 Key，等于把额度开放给所有访问者。更稳妥的做法是**线上不配 Key**（离线模板足够展示链路），
     或者换一个限额很低的小模型 Key，并在面试时再演示真实 LLM 调用。
5. 点 **Deploy!**，首次构建约 2–5 分钟。日志里出现 `Your app is live` / 页面出来即成功。

### 部署失败怎么看

| 现象 | 原因与处理 |
|---|---|
| 构建日志 `ModuleNotFoundError: plotly` | `requirements.txt` 没推到仓库，或改完没重新 commit |
| 日志 `Could not find page: app.py` | Main file path 填错，应填根目录下的 `app.py` |
| 页面一直转圈 / `WebSocket` 报错 | 等 30 秒刷新；公司网络若拦了 websocket，换手机热点试 |
| 手机上打开是空白 | 首次冷启动需要 20–40 秒，刷新一次即可 |
| 改了代码线上没变化 | 每次 `git push` 后 Cloud 会自动重新部署，等 1 分钟或点右上角 **Rerun** |

### 部署后自检

- 用**无痕窗口**打开链接，确认不需要登录也能访问（这才是 HR 看到的状态）；
- 手机上打开一遍：侧栏默认收起、卡片纵向堆叠、热力图可横向查看；
- 把 6 个页签各点一遍，再点一次「生成经营诊断报告」；
- 把链接发到微信里点开——国内网络下 `*.streamlit.app` 可能较慢，准备方案 B。

## 4. 方案 B：国内网络更稳的兜底链接（可选，3 分钟）

`docs/index.html` 是一份**自包含静态页**（不依赖后端），仓库里已经有。打开 GitHub 仓库
**Settings → Pages → Source 选 Deploy from a branch → Branch 选 `main` / 目录选 `/docs` → Save**，
一两分钟后得到：

```
https://<your-id>.github.io/dealer-pnl-agent/
```

它打开即渲染、无需冷启动，适合放在简历里当「秒开版」；把 Streamlit 链接作为「可交互版」并列放。
两个链接一静一动，HR 无论网络都能看到东西，面试时也能顺带解释部署取舍。

> 如果连 GitHub Pages 也慢，备选托管：Hugging Face Spaces（新建 Space → SDK 选 Streamlit → 上传 `app.py` +
> `requirements.txt`）、Zeabur / Render（选 Python 服务，启动命令
> `streamlit run app.py --server.port $PORT --server.address 0.0.0.0`）。免费额度足够投递期使用。

## 5. 写进简历第一行（关键一步）

**不要只贴裸链接**。简历第一行给「项目名 + 一句价值 + 可点击链接」，例如：

> **多国门店经营异常监测与归因 Agent** ｜ 可交互 Demo：dealer-pnl-agent.streamlit.app ｜ 代码：github.com/your-id/dealer-pnl-agent

导出 PDF 前确认链接是**超链接**（Word 里选中文字 → 插入超链接，再导 PDF），否则 HR 在纸质/静态预览里点不开。
同时在 GitHub 仓库 **About** 里填上网站和 Topics（`streamlit`, `llm`, `financial-analysis`, `anomaly-detection`），
并把 README 顶部的占位链接换成真实地址、放一张 `docs/01_overview.png`。

**60 秒演示路线（自己练两遍，面试时直接共享屏幕）**：

1. 总览：热力图一屏定位 12 店 24 月异常（10 秒）；
2. Top5：念出 Top1 异动与「增收不增利」标签（10 秒）；
3. 三级拆解：指着瀑布图讲「营收 +612 万、利润 −36.9 万，钱被毛利率和费用吃掉了」（15 秒）；
4. 情景测算：现场拖一下「售后毛利提升」滑块，让 Tier 分层变化（10 秒）；
5. AI 报告：点生成，指溯源命中率 100%（10 秒）；
6. 评测：一句「事件级 Precision 100% / Recall 85.7%，漏报是故意留的边界样本」（5 秒）。

## 6. 之后每次更新

```bash
git add . && git commit -m "feat: xxx" && git push
```

Cloud 会自动重新部署（约 1 分钟）。改主题改 `.streamlit/config.toml`，改依赖改 `requirements.txt`，
**任何情况下都不要把真实 Key 写进 `app.py`、README 或截图**。

---

## 附：为什么用 Streamlit，而不是 Next.js 自己做前端

投递期最重要的不是技术栈炫技，而是**让招聘方在 30 秒内看到你的业务判断**。Streamlit 让你只用 Python
就把「筛选、调参、重算、图表、下载」跑通，且和后面的 pandas 分析代码共用同一套函数（页面上的每次筛选、
每次拖滑块都是真实重算，不是预录动画）。面试被问到时可以补一句：「交互层是 Streamlit，核心计算被抽成了
`run_all.py` 的同一套函数，前端随时可替换成 React + FastAPI，模型与口径不变。」这体现的是分层意识，
而不是框架偏好。
