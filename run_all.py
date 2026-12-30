"""一键端到端运行：数据 → 检测归因 → 报告 → 评测 → 展示页。"""

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
STEPS = [
    "src/generate_data.py",
    "src/analyze.py",
    "src/report.py",
    "src/evaluate.py",
    "src/build_dashboard.py",
]

for step in STEPS:
    print(f"\n=== {step} ===")
    subprocess.run([sys.executable, str(ROOT / step)], check=True)
