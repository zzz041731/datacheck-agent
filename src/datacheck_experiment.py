# -*- coding: utf-8 -*-
"""
数诊 DataCheck —— 目标泄漏检测可复现实验
自包含：造数据 -> 双模型对比 -> AUC秩分离度检测 -> 输出报告
运行: python datacheck_experiment.py
"""
import os, json, numpy as np, pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score, accuracy_score
from sklearn.model_selection import train_test_split
import joblib

BASE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(BASE, "数诊实验产物")
os.makedirs(os.path.join(OUT, "data"), exist_ok=True)
os.makedirs(os.path.join(OUT, "models"), exist_ok=True)
os.makedirs(os.path.join(OUT, "results"), exist_ok=True)

rng = np.random.default_rng(20261210)
N = 3000

# ---------- 1. 造学生成绩数据 ----------
study_hours = rng.normal(6, 2.5, N).clip(0, 14)
attendance   = rng.normal(0.82, 0.12, N).clip(0.3, 1.0)
homework     = rng.normal(0.75, 0.15, N).clip(0, 1.0)
prev_score   = rng.normal(68, 13, N).clip(20, 100)

logit = -10.2 + 0.28*study_hours + 3.2*attendance + 1.4*homework + 0.055*prev_score
p_fail = 1/(1+np.exp(logit))
y = (rng.random(N) < p_fail).astype(int)   # 1=挂科

# 泄漏列A：直接复制标签的变体（线性泄漏）—— "重修通知标记"
leak_linear = np.where(y==1, rng.normal(1, 0.3, N), rng.normal(0, 0.3, N))

# 泄漏列B：非线性/离群值泄漏 —— "教务系统内部编码"
# y=1(挂科) 主体落在高分区 [8,9]，y=0 主体落在低分区 [0,1]：秩上完美分离
# 掺入极少量(0.3%)反向极端离群值，Pearson 被拉到接近0，但秩分离(AUC)仍≈1
base = np.where(y==1, rng.uniform(8, 9, N), rng.uniform(0, 1, N))
outlier_mask = rng.random(N) < 0.003
outlier_vals = np.where(y[outlier_mask]==1, rng.uniform(-5000, -4000, outlier_mask.sum()),
                        rng.uniform(4000, 5000, outlier_mask.sum()))
leak_nonlinear = base.copy()
leak_nonlinear[outlier_mask] = outlier_vals

df = pd.DataFrame({
    "学号": [f"S2026{i:04d}" for i in range(N)],
    "周学习时长": np.round(study_hours,2),
    "出勤率": np.round(attendance,3),
    "作业完成率": np.round(homework,3),
    "上学期均分": np.round(prev_score,1),
    "重修通知标记": np.round(leak_linear,3),
    "教务系统内部编码": np.round(leak_nonlinear,3),
    "是否挂科": y,
})
df.to_csv(os.path.join(OUT,"data","student_records.csv"), index=False, encoding="utf-8-sig")

# ---------- 2. 相关性 vs AUC 对比 ----------
features = ["周学习时长","出勤率","作业完成率","上学期均分","重修通知标记","教务系统内部编码"]
rows=[]
for f in features:
    x = df[f].values
    auc = roc_auc_score(y, x)
    sep = max(auc, 1-auc)          # 秩分离度：取偏离0.5更大的一侧
    pear = np.corrcoef(x, y)[0,1]
    rows.append({"特征":f, "Pearson":round(abs(pear),4), "AUC":round(auc,4), "秩分离度":round(sep,4)})
corr_table = pd.DataFrame(rows).sort_values("秩分离度", ascending=False)

# ---------- 3. 双模型对比 ----------
X_clean = df[["周学习时长","出勤率","作业完成率","上学期均分"]]
X_withA = df[["周学习时长","出勤率","作业完成率","上学期均分","重修通知标记"]]
X_withB = df[["周学习时长","出勤率","作业完成率","上学期均分","教务系统内部编码"]]
X_all   = df[features]

def train_eval(X, name, fname):
    Xtr,Xte,ytr,yte = train_test_split(X,y,test_size=0.3,random_state=42,stratify=y)
    m = RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=-1)
    m.fit(Xtr,ytr)
    acc = accuracy_score(yte, m.predict(Xte))
    auc = roc_auc_score(yte, m.predict_proba(Xte)[:,1])
    joblib.dump(m, os.path.join(OUT,"models",fname))
    return {"方案":name,"准确率":round(acc,4),"AUC":round(auc,4)}

res = [
    train_eval(X_clean, "仅干净特征（真实水平）", "model_clean.pkl"),
    train_eval(X_withA, "含线性泄漏（重修通知标记）", "model_leak_linear.pkl"),
    train_eval(X_withB, "含非线性泄漏（内部编码）", "model_leak_nonlinear.pkl"),
    train_eval(X_all,   "全部特征", "model_all.pkl"),
]
res_table = pd.DataFrame(res)

# ---------- 4. 自动检测规则：AUC 秩分离度阈值 ----------
detected = corr_table[corr_table["秩分离度"] >= 0.95]["特征"].tolist()
pearson_missed = corr_table[(corr_table["秩分离度"]>=0.95) & (corr_table["Pearson"]<0.5)]["特征"].tolist()

# ---------- 5. 输出 ----------
corr_table.to_csv(os.path.join(OUT,"results","特征诊断表.csv"), index=False, encoding="utf-8-sig")
res_table.to_csv(os.path.join(OUT,"results","双模型对比.csv"), index=False, encoding="utf-8-sig")

report = {
    "样本数": N,
    "正类(挂科)占比": round(float(y.mean()),4),
    "特征诊断": corr_table.to_dict("records"),
    "模型对比": res,
    "AUC阈值0.95检出的泄漏列": detected,
    "Pearson<0.5漏检但AUC检出": pearson_missed,
    "干净模型准确率": res[0]["准确率"],
    "最优泄漏模型准确率": max(res[1:], key=lambda r:r["准确率"])["准确率"],
}
with open(os.path.join(OUT,"results","report.json"),"w",encoding="utf-8") as f:
    json.dump(report,f,ensure_ascii=False,indent=2)

print("=== 特征诊断（按秩分离度） ===")
print(corr_table.to_string(index=False))
print("\n=== 模型对比 ===")
print(res_table.to_string(index=False))
print("\n=== 检出结论 ===")
print("AUC阈值检出泄漏列:", detected)
print("Pearson漏检的:", pearson_missed)
print("干净准确率:", res[0]["准确率"], " 泄漏虚高:", max(r["准确率"] for r in res[1:]))
