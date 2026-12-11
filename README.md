# 数诊 DataCheck

> 不给「数据没问题」的安慰，给一份可签字的数据诊断书。

面向学生与初级分析师的**数据体检智能体**：建模前判断一份数据到底能不能用，并把每条结论绑定到可复核的证据上。核心能力是**目标泄漏检测**——把那些让准确率虚高、一碰真实场景就崩的隐蔽问题揪出来。

## 核心发现（一句话）

**用相关系数查二分类数据的目标泄漏，方法本身就是错的。**
二分类目标与连续特征的 Pearson 相关系数数学上限只有 √(2/π) ≈ 0.798——一个完全决定标签的特征，相关系数也可能很低。本项目用 **AUC 秩分离度**替代，并把统计判据与语义判断结合。

实测证据：一个泄漏列 Pearson 仅 **0.0725**（常规工具判定"无关"），AUC 秩分离度却达 **0.9841**，被数诊精准命中。

## 能做什么

- **六维并行诊断**：目标泄漏 / 缺失值 / 异常值 / 类别失衡 / 数据不一致 / 重复样本
- **证据链**：每条结论标注列名、样本行号、统计量、判定依据，可逐条复核
- **风险裁决**：高 / 中 / 低分级；高相关 ≠ 泄漏，避免误伤真实强特征
- **安全机制**：原始数据只读；修复建议生成代码，但需人工确认后才执行

## 快速开始

```bash
pip install numpy pandas scikit-learn joblib

# 对任意 CSV 做体检：传数据文件 + 目标列名
python src/datacheck_cli.py data/student_records.csv 是否挂科
```

输出示例：逐特征的 Pearson / AUC / 秩分离度 / 风险等级表，以及高风险泄漏列清单。工具会自动排除学号这类高基数 ID 列，避免假阳性。

## 可复现实验

两套实验，随机种子固定为 `20261210`，任何人重跑数字一致。

```bash
python src/datacheck_experiment.py       # 合成学生数据：演示准确率暴跌
python src/datacheck_experiment_real.py  # UCI 真实数据：验证检测方法
```

### 结果一：合成学生数据（准确率暴跌演示）

| 方案 | 准确率 | AUC |
|---|---|---|
| 仅干净特征（真实水平） | 0.7556 | 0.7507 |
| 含线性泄漏（重修通知标记） | 0.9600 | 0.9930 |
| 含非线性泄漏（内部编码） | 0.9989 | 1.0000 |

### 结果二：UCI 乳腺癌真实数据（检测方法验证）

- 数据主体：UCI Breast Cancer Wisconsin，569 例真实病例，6 个真实特征
- 人为植入 2 列泄漏，用于验证检出能力
- 阈值 0.98 下：**2/2 泄漏全部检出，零误报**
- 隐蔽泄漏列 Pearson 0.0725，秩分离度 0.9841，照样抓出

完整数字见 `results/synthetic/report.json` 与 `results/real/report.json`。

## 平台模型接入（OpenCSG AI Gateway）

赛事要求核心功能经社区平台模型调用。本项目把诊断结论交给平台大模型生成「可签字的数据质量诊断书」：

```bash
export CSG_API_KEY=gw-sk-你的网关Key   # OpenCSG 个人信息里创建，勿入库
export CSG_MODEL=deepseek-v4-flash      # 平台可用模型
python src/datacheck_platform.py results/real/report.json
```

- 接口：`https://opencsg.com/aigateway/v1/chat/completions`（OpenAI 兼容）
- 密钥仅从环境变量读取；无 Key 时自动降级为本地模板报告，离线也可完整演示
- 盐城参赛作品 PPT 第 4 页详述了接入方案：`docs/数诊_盐城参赛作品.pdf`

## 目录结构

```
src/   检测工具 + 两套可复现实验脚本 + 平台模型接入模块
data/  演示数据集（合成学生数据 / UCI 真实数据+植入泄漏）
results/  两套实验的模型对比、特征诊断表、JSON 报告
results/tests/  2 条实跑测试记录（复赛要求）
docs/  盐城参赛作品 PPT（8 页，含平台模型接入方案）+ 提交后与复赛准备说明
```

## 复赛材料（规则原文要求四项）

| 要求 | 状态 |
|---|---|
| 可演示原型 | ✅ `src/datacheck_cli.py` + 展示站 + 演示视频 |
| 至少 2 条测试记录 | ✅ `results/tests/` 下两份实跑诊断报告 |
| 简要运行成本说明 | ✅ 本地检测零 API 成本；单次 CLI 实测 4.6–5.0 秒。平台 Token 消耗按账单据实填 |
| 平台模型成功调用记录 | 申领网关 Key 后运行 `src/datacheck_platform.py` 生成 |

复现测试记录：
```bash
python src/datacheck_cli.py data/student_records.csv "是否挂科"
python src/datacheck_cli.py data/breast_cancer_with_leakage.csv "诊断结果(恶性=1)"
```
检测阈值统一 `THRESHOLD=0.98`（与 `datacheck_experiment_real.py` 一致），高基数标识列自动跳过，两份测试均零误报。

## 诚实声明

- 合成学生数据完全合成，用于演示"虚假准确率被戳穿"。
- UCI 数据主体是真实公开基准；植入的 2 列泄漏为人为构造，仅用于验证检测方法。
- 检测阈值 0.98 针对本数据集设定；生产环境需用统计检验 + 语义规则重新校准。
- 本项目证明的是**方法有效性**，不是某个业务系统的部署成果。

## 参赛信息

- 赛事：开放引力 OPC 挑战赛（盐城站）/ 智赋香江 AI 智能体应用大赛 / Create AI Agents Championship (Dubai)
- 参赛作品 PPT（盐城 8 页版，含平台模型接入方案）：`docs/数诊_盐城参赛作品.pdf`
- 演示视频：90 秒核心钩子——戳穿 0.9989 的虚假准确率
- 在线展示：https://datacheck-agent.app.workbuddy.host/?sharecode=JC6NQDWGVN
