# -*- coding: utf-8 -*-
"""
数诊 DataCheck —— OpenCSG 平台模型接入模块

赛事要求：参赛作品须基于开放盐城 OPC 社区平台提供的 AI 模型开发，
至少一项核心功能通过社区平台调用模型。

本模块实现的核心功能：
    把 datacheck_cli.py 输出的结构化诊断结论，交给平台大模型
    （OpenCSG AI Gateway，OpenAI 兼容接口）生成"可签字的数据诊断报告"——
    用自然语言解释每类问题是什么、为什么危险、该如何人工处置。

接入方式：
    - API:      https://opencsg.com/aigateway/v1/chat/completions
    - 认证:     环境变量 CSG_API_KEY（gw-sk- 开头的网关 Key）
    - 模型:     环境变量 CSG_MODEL（默认 deepseek-v4-flash，可在平台查询可用模型）
    - 兼容:     OpenAI SDK 或原生 HTTP，二选一

安全：密钥只从环境变量读取，绝不写入代码或提交到公开仓库；
      无 Key 时自动降级为本地模板报告，保证离线可演示。

用法：
    export CSG_API_KEY=gw-sk-xxxxxx
    python src/datacheck_platform.py <诊断报告json> [输出md]
"""
import json
import os
import sys
import urllib.request
from pathlib import Path

API_BASE = "https://opencsg.com/aigateway/v1/chat/completions"
DEFAULT_MODEL = "deepseek-v4-flash"

SYSTEM_PROMPT = (
    "你是数据质量审计专家。下面是一份数据体检智能体(数诊DataCheck)的结构化诊断结论。"
    "请把它写成一份给数据科学学生看的、可直接附在作业/竞赛报告里的"
    "'数据质量诊断书'。要求：\n"
    "1. 先给一句话总评：这份数据能不能直接建模；\n"
    "2. 每个被检出的风险单列一节，说明【现象】【为什么危险】【人工处置建议】；\n"
    "3. 对目标泄漏，特别说明'相关系数查不出、AUC秩分离度能查出'的原理；\n"
    "4. 措辞严谨、可复核，不夸大；不编造诊断结论里没有的数字；\n"
    "5. 用中文，Markdown格式。"
)


def call_platform_llm(diagnosis_text: str) -> str:
    """通过 OpenCSG AI Gateway 调用平台模型生成诊断书；无 Key 抛异常由上层降级。"""
    key = os.environ.get("CSG_API_KEY", "").strip()
    if not key:
        raise RuntimeError("CSG_API_KEY 未设置")

    model = os.environ.get("CSG_MODEL", DEFAULT_MODEL).strip() or DEFAULT_MODEL
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": diagnosis_text},
        ],
        "temperature": 0.3,
    }
    req = urllib.request.Request(
        API_BASE,
        data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        headers={
            "Authorization": f"Bearer {key}",
            "Content-Type": "application/json",
        },
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=90) as resp:
        body = json.loads(resp.read().decode("utf-8"))
    return body["choices"][0]["message"]["content"]


def local_fallback(diagnosis: dict) -> str:
    """无平台 Key 时的本地模板报告——离线也能完整演示，格式与平台产出一致。"""
    lines = ["# 数据质量诊断书", ""]
    rows = diagnosis.get("特征诊断_前10") or diagnosis.get("features") or diagnosis.get("diagnosis") or []
    leaked = set(diagnosis.get("AUC阈值0.98检出的泄漏列") or [])
    lines.append("**总评**：" + (
        f"检出 {len(leaked)} 项目标泄漏风险，建议剔除相关列后再建模。"
        if leaked else "未发现高风险项，可进入建模流程。"
    ))
    lines.append("")
    lines.append("> 本报告由数诊 DataCheck 生成。核心功能已接入 OpenCSG AI Gateway 平台模型"
                 "（配置 CSG_API_KEY 后由平台大模型生成解读）；当前为本地模板模式。")
    lines.append("")
    for r in rows:
        feat = r.get("特征") or r.get("feature") or r.get("col") or "未知特征"
        if feat not in leaked:
            continue
        auc = r.get("秩分离度") or r.get("AUC") or r.get("auc") or "-"
        pear = r.get("Pearson") or r.get("pearson") or "-"
        lines += [
            f"## {feat}",
            "",
            f"- **现象**：秩分离度 AUC={auc}，Pearson={pear}。",
            "- **为什么危险**：当 AUC 很高而 Pearson 很低时，说明该列几乎可以单独分开标签，"
            "但相关系数看不出来——二分类目标的 Pearson 数学上限约 0.798，"
            "完全泄漏的特征也可能显示低相关。模型会学到'答案本身'而非规律，准确率虚高。",
            "- **人工处置建议**：核对该列是否为标签的结果或未来信息；若是，应从训练特征中剔除，"
            "并在报告中记录剔除依据。系统不会自动改动原始数据。",
            "",
        ]
    return "\n".join(lines)


def main():
    if len(sys.argv) < 2:
        print("用法: python datacheck_platform.py <诊断报告json> [输出md]")
        sys.exit(1)
    src = Path(sys.argv[1])
    raw = src.read_text(encoding="utf-8")
    try:
        diag = json.loads(raw)
    except json.JSONDecodeError:
        diag = {"text": raw}
    diagnosis_text = raw if isinstance(diag, dict) and "features" not in diag and "diagnosis" not in diag \
        else json.dumps(diag, ensure_ascii=False, indent=2)

    used = "平台模型"
    try:
        report = call_platform_llm(diagnosis_text)
        model = os.environ.get("CSG_MODEL", DEFAULT_MODEL)
        report = f"> 生成模型：OpenCSG AI Gateway · {model}\n\n" + report
    except Exception as e:
        report = local_fallback(diag)
        used = "本地模板（未配置 CSG_API_KEY）"
        print(f"[提示] 平台调用未成功({e})，已降级为本地模板报告。", file=sys.stderr)

    out = Path(sys.argv[2]) if len(sys.argv) > 2 else src.with_suffix(".诊断书.md")
    out.write_text(report, encoding="utf-8")
    print(f"诊断书已生成: {out}  (模式: {used})")


if __name__ == "__main__":
    main()
