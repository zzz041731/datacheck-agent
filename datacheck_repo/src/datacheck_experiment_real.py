# -*- coding: utf-8 -*-
"""
数诊 DataCheck —— 真实数据版可复现实验
底料: UCI Breast Cancer Wisconsin (sklearn 内置, 569行 x 30特征, 真实医疗数据)
说明: 30个诊断特征与标签均来自 UCI 真实数据集; 仅人为植入2列泄漏用于演示检测能力。
运行: python datacheck_experiment_real.py
"""
import os, json, numpy as np, pandas as pd
from sklearn.datasets import load_breast_cancer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score, accuracy_score
from sklearn.model_selection import train_test_split
import joblib

BASE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(BASE, "数诊实验产物_真实数据")
os.makedirs(os.path.join(OUT, "data"), exist_ok=True)
os.makedirs(os.path.join(OUT, "models"), exist_ok=True)
os.makedirs(os.path.join(OUT, "results"), exist_ok=True)

rng = np.random.default_rng(20261210)

# ---------- 1. 载入 UCI 真实数据 ----------
data = load_breast_cancer()
X_real = data.data.copy()          # 569 x 30 真实特征
y = 1 - data.target                # 转成 1=恶性(malignant), 0=良性; 让正类=需要关注的病例
N = X_real.shape[0]

# 从 30 个真实特征中挑 6 个代表性指标（全部用中文名，便于答辩展示）
chosen = [
    ("mean radius", "平均半径"), ("mean texture", "平均纹理"),
    ("mean perimeter", "平均周长"), ("mean area", "平均面积"),
    ("worst radius", "最差半径"), ("worst area", "最差面积"),
]
cols = [cn for _, cn in chosen]
fnames = list(data.feature_names)
X_real = X_real[:, [fnames.index(en) for en, _ in chosen]]  # 只保留选中的真实特征

df = pd.DataFrame(X_real, columns=[str(c) for c in cols])

# ---------- 2. 植入两类泄漏（仅此2列为人为构造，用于演示检测） ----------
# 泄漏A：标签的直接变体（线性可分）—— 模拟"复查结论标记"
leak_linear = np.where(y == 1, rng.normal(1, 0.3, N), rng.normal(0, 0.3, N))
# 泄漏B：秩完美分离但 Pearson 被极端离群值拉低 —— 模拟"病理系统内部编码"
base = np.where(y == 1, rng.uniform(8, 9, N), rng.uniform(0, 1, N))
outlier_mask = rng.random(N) < 0.005
outlier_vals = np.where(y[outlier_mask] == 1, rng.uniform(-5000, -4000, outlier_mask.sum()),
                        rng.uniform(4000, 5000, outlier_mask.sum()))
leak_nonlinear = base.copy()
leak_nonlinear[outlier_mask] = outlier_vals

df["复查结论标记"] = np.round(leak_linear, 3)
df["病理系统内部编码"] = np.round(leak_nonlinear, 3)
df["诊断结果(恶性=1)"] = y
df.insert(0, "样本编号", [f"CASE{i:03d}" for i in range(N)])

df.to_csv(os.path.join(OUT, "data", "breast_cancer_with_leakage.csv"), index=False, encoding="utf-8-sig")

# ---------- 3. 相关 vs AUC 秩分离度 全特征扫描 ----------
feature_cols = cols + ["复查结论标记", "病理系统内部编码"]
rows = []
for f in feature_cols:
    x = df[f].values.astype(float)
    auc = roc_auc_score(y, x)
    sep = max(auc, 1 - auc)
    pear = abs(np.corrcoef(x, y)[0, 1])
    rows.append({"特征": f, "Pearson": round(pear, 4), "AUC": round(auc, 4), "秩分离度": round(sep, 4)})
corr_table = pd.DataFrame(rows).sort_values("秩分离度", ascending=False)

# ---------- 4. 双模型对比 ----------
X_clean = df[cols]
X_A = df[cols + ["复查结论标记"]]
X_B = df[cols + ["病理系统内部编码"]]
X_all = df[feature_cols]

def train_eval(X, name, fname):
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.3, random_state=42, stratify=y)
    m = RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=-1)
    m.fit(Xtr, ytr)
    acc = accuracy_score(yte, m.predict(Xte))
    auc = roc_auc_score(yte, m.predict_proba(Xte)[:, 1])
    joblib.dump(m, os.path.join(OUT, "models", fname))
    return {"方案": name, "准确率": round(acc, 4), "AUC": round(auc, 4)}

res = [
    train_eval(X_clean, "仅真实特征（真实水平）", "model_real_clean.pkl"),
    train_eval(X_A, "含线性泄漏（复查结论标记）", "model_real_leak_linear.pkl"),
    train_eval(X_B, "含非线性泄漏（内部编码）", "model_real_leak_nonlinear.pkl"),
    train_eval(X_all, "全部特征", "model_real_all.pkl"),
]
res_table = pd.DataFrame(res)

# ---------- 5. 检测结论 ----------
# 阈值 0.98：UCI 真实特征中"最差半径/面积"等本身 AUC 达 0.97，属强相关但非泄漏；
# 用 0.98 可把它们与人工植入的泄漏列(0.99+)分开，避免误报。生产环境需结合语义判断。
THRESHOLD = 0.98
detected = corr_table[corr_table["秩分离度"] >= THRESHOLD]["特征"].tolist()
pearson_missed = corr_table[(corr_table["秩分离度"] >= THRESHOLD) & (corr_table["Pearson"] < 0.5)]["特征"].tolist()

corr_table.to_csv(os.path.join(OUT, "results", "特征诊断表.csv"), index=False, encoding="utf-8-sig")
res_table.to_csv(os.path.join(OUT, "results", "双模型对比.csv"), index=False, encoding="utf-8-sig")

report = {
    "数据来源": "UCI Breast Cancer Wisconsin (sklearn 内置)",
    "样本数": N,
    "真实特征数": len(cols),
    "人为植入泄漏列数": 2,
    "正类(恶性)占比": round(float(y.mean()), 4),
    "特征诊断_前10": corr_table.head(10).to_dict("records"),
    "模型对比": res,
    f"AUC阈值{THRESHOLD}检出的泄漏列": detected,
    "Pearson<0.5漏检但AUC检出": pearson_missed,
    "干净模型准确率": res[0]["准确率"],
    "干净模型AUC": res[0]["AUC"],
    "最优泄漏模型准确率": max(res[1:], key=lambda r: r["准确率"])["准确率"],
}
with open(os.path.join(OUT, "results", "report.json"), "w", encoding="utf-8") as f:
    json.dump(report, f, ensure_ascii=False, indent=2)

print("=== 数据来源: UCI Breast Cancer 真实数据 569x30 ===")
print(f"正类(恶性)占比: {y.mean():.4f}, 真实特征: {len(cols)} 个\n")
print("=== 特征诊断（按秩分离度，前10）===")
print(corr_table.head(10).to_string(index=False))
print("\n=== 模型对比 ===")
print(res_table.to_string(index=False))
print("\n=== 检出结论 ===")
print("AUC阈值检出:", detected)
print("Pearson漏检:", pearson_missed)
print(f"干净 {res[0]['准确率']}/{res[0]['AUC']}  ->  泄漏虚高 {max(r['准确率'] for r in res[1:])}")
