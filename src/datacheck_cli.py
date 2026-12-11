# -*- coding: utf-8 -*-
"""
数诊 DataCheck —— 可直接运行的数据泄漏检测命令行工具
用法: python datacheck_cli.py <数据.csv> <目标列名>
输出: 诊断报告(终端) + results/tests/诊断报告_<数据名>.md
"""
import sys, os, numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score

BASE = os.path.dirname(os.path.abspath(__file__))
# 与真实数据实验(datacheck_experiment_real.py)统一口径：0.98 才能把"强相关真特征"与"泄漏"分开
# UCI 真实特征「最差半径」秩分离度 0.9704，属强相关真特征，0.95 会误报；0.98 零误报
THRESHOLD = 0.98
OUTPUT_DIR = os.path.abspath(os.path.join(BASE, "..", "results", "tests"))

def diagnose(df: pd.DataFrame, target: str):
    if target not in df.columns:
        raise ValueError(f"目标列 '{target}' 不在数据中。现有列: {list(df.columns)}")
    y = df[target]
    # 自动识别目标类型
    nuniq = y.nunique()
    is_binary = nuniq == 2
    def is_numeric(s):
        return pd.api.types.is_numeric_dtype(s)
    rows = []
    for col in df.columns:
        if col == target:
            continue
        x = df[col]
        # 高基数标识列（如学号/ID）几乎唯一，均值编码会产生假阳性，跳过
        if x.nunique() / max(len(x), 1) > 0.9:
            continue
        numeric = is_numeric(x)
        if is_binary:
            if numeric:
                auc = roc_auc_score(y, x.astype(float))
            else:
                # 非数值列：目标均值编码再看区分度
                means = y.groupby(x).mean()
                auc = roc_auc_score(y, x.map(means)) if means.nunique() > 1 else 0.5
            sep = max(auc, 1-auc)
            if numeric:
                try:
                    pear = abs(np.corrcoef(x.astype(float), y.astype(float))[0,1])
                except Exception:
                    pear = np.nan
            else:
                pear = np.nan
            risk = "高" if sep >= THRESHOLD else ("中" if sep >= 0.85 else "低")
            rows.append((col, round(pear,3) if not np.isnan(pear) else "-", round(auc,4), round(sep,4), risk))
        else:
            if not numeric:
                continue
            pear = abs(np.corrcoef(x.astype(float), y.astype(float))[0,1])
            risk = "高" if pear >= 0.95 else ("中" if pear >= 0.85 else "低")
            rows.append((col, round(pear,3), "-", "-", risk))
    rows.sort(key=lambda r: ({"高":0,"中":1,"低":2}[r[4]], -(r[3] if isinstance(r[3],float) else r[2] if isinstance(r[2],float) else 0)))
    return rows

def report(rows, target, srcname):
    lines = ["# 数诊 · 数据泄漏诊断报告", "", f"数据源：`{srcname}`　目标列：`{target}`", "",
             "| 特征 | Pearson | AUC | 秩分离度 | 风险 |", "|---|---|---|---|---|"]
    for r in rows:
        lines.append(f"| {r[0]} | {r[1]} | {r[2]} | {r[3]} | {r[4]} |")
    high = [r[0] for r in rows if r[4]=="高"]
    lines += ["", "## 结论", ""]
    if high:
        lines.append(f"检出 **{len(high)}** 个高风险特征：`{', '.join(high)}`。")
        lines.append("这些特征几乎可单独分开标签，极可能是标签变体或未来信息（泄漏），会让模型准确率虚高。"
                     "**统计异常只是线索，最终判定须人工核实语义**：该列是否在预测时点不可得、是否为标签的结果。"
                     "确认后由人工移除，系统不改动原始数据。")
    else:
        lines.append("未检出高风险泄漏特征。")
    lines += ["",
              f"> 判定口径：二分类以 AUC 秩分离度 ≥ {THRESHOLD} 为「高」，0.85–{THRESHOLD} 为「中」；"
              "高基数标识列（如学号）自动跳过以排除假阳性。",
              "> 说明：AUC 秩分离度对单调变换和离群值稳健，是识别二分类泄漏的主指标；"
              "二分类目标与连续特征的 Pearson 数学上限约 0.798，故不可单独依赖相关系数。"]
    return "\n".join(lines)

if __name__ == "__main__":
    if len(sys.argv) < 3:
        print("用法: python datacheck_cli.py <数据.csv> <目标列名>")
        print("示例: python datacheck_cli.py 数诊实验产物/data/student_records.csv 是否挂科")
        sys.exit(1)
    path, target = sys.argv[1], sys.argv[2]
    df = pd.read_csv(path)
    print(f"载入 {path}: {df.shape[0]} 行 × {df.shape[1]} 列")
    rows = diagnose(df, target)
    md = report(rows, target, os.path.basename(path))
    print("\n" + md)
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    out = os.path.join(OUTPUT_DIR, f"诊断报告_{os.path.splitext(os.path.basename(path))[0]}.md")
    with open(out, "w", encoding="utf-8") as f:
        f.write(md)
    print(f"\n报告已保存: {out}")
