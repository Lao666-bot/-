# -*- coding: utf-8 -*-
"""
复杂场景测试脚本 v2 — 支持 command_type 评分
==============================================
用法：
    python test_complex.py              # 默认加载 merged_model
    python test_complex.py --base       # 加载原始基座（对比）
"""

import os
import sys
import json
import re
import torch
import argparse
from transformers import AutoModelForCausalLM, AutoTokenizer

# ── 路径 ──
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_PATH = os.path.join(BASE_DIR, "Qwen3.5-0.8B")
MERGED_PATH = os.path.join(BASE_DIR, "smart_home_lora", "merged_model")

# ── System Prompt（精简版——与训练数据一致）──
LAYER2_SYSTEM_PROMPT = (
    "你是智能家居助手。根据用户输入判断意图并输出对应格式：\n"
    "1. 设备控制相关 → 输出 JSON，必须包含 command_type 字段\n"
    "   command_type 可选值：simple / chain / timer / condition / delay / cancel\n"
    "2. 非设备控制（日常对话、闲聊、问询等）→ 用自然语言直接回复"
)


# ── expect_type → 期望 command_type 映射 ──
EXPECT_TYPE_MAP = {
    # 时间触发类 → timer
    "time_device": "timer",
    "time_device_params": "timer",
    "time_condition": "condition",  # 条件优先
    # 条件触发类 → condition
    "condition_device": "condition",
    "condition_device_params": "condition",
    # 组合类 → condition (含 time sensor)
    "complex": "condition",
    "complex_cancel": "cancel",
    "complex_schedule": "timer",
    # 连锁 → chain
    "chain": "chain",
    # 延迟/持续 → delay
    "delay": "delay",
    "duration": "delay",
    # 参数调节 → simple (单独调参)
    "device_params": "simple",
    # 取消/修改 → cancel
    "cancel": "cancel",
    "modify": "cancel",
    # 查询 → 自然语言（模型应回复而非 JSON）
    "query": "natural_language",
    # 模糊隐含 → simple (单设备) 或 chain (多设备)
    "implicit": "simple",
    "implicit_condition": "condition",
    "implicit_complex": "chain",
}


def load_model(use_base=False):
    if use_base:
        path = MODEL_PATH
        print(f"[INFO] 加载原始基座: {path}")
    else:
        if os.path.isdir(MERGED_PATH):
            path = MERGED_PATH
            print(f"[INFO] 加载合并模型: {path}")
        else:
            path = MODEL_PATH
            print(f"[INFO] merged_model 不存在，加载基座: {path}")

    tokenizer = AutoTokenizer.from_pretrained(path, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        path, torch_dtype=torch.float16, device_map="auto", trust_remote_code=True
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    return model, tokenizer


def generate(model, tokenizer, user_input, temperature=0.3):
    """单轮推理（无上下文）。"""
    messages = [
        {"role": "system", "content": LAYER2_SYSTEM_PROMPT},
        {"role": "user", "content": user_input},
    ]
    text_input = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True,
    )
    inputs = tokenizer([text_input], return_tensors="pt").to(model.device)

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=256,
            temperature=temperature,
            top_p=0.9,
            do_sample=True,
            repetition_penalty=1.1,
            pad_token_id=tokenizer.eos_token_id,
        )

    new_tokens = outputs[0][inputs["input_ids"].shape[1]:]
    raw = tokenizer.decode(new_tokens, skip_special_tokens=True).strip()
    return raw


def extract_json(raw):
    """从模型输出中提取 JSON（支持 markdown 代码块包裹）。"""
    # 尝试直接解析
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        pass

    # 去除 markdown 代码块
    cleaned = re.sub(r'^```\w*\n?', '', raw)
    cleaned = re.sub(r'\n?```$', '', cleaned).strip()
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        pass

    # 提取第一个 JSON 对象
    m = re.search(r'\{[^{}]*\}', raw, re.DOTALL)
    if m:
        try:
            return json.loads(m.group())
        except json.JSONDecodeError:
            pass

    # 尝试提取嵌套 JSON（chain/timer 等含 actions 数组）
    depth = 0
    start = -1
    for i, ch in enumerate(raw):
        if ch == '{':
            if depth == 0:
                start = i
            depth += 1
        elif ch == '}':
            depth -= 1
            if depth == 0 and start >= 0:
                try:
                    return json.loads(raw[start:i+1])
                except json.JSONDecodeError:
                    break
    return None


def evaluate_result(test_item, parsed_json, raw_output):
    """
    评分逻辑：
    1. command_type 是否正确（核心）
    2. 关键字段是否齐全
    3. event/设备名是否匹配期望
    返回 (score, details)  score: 0~2 (2=完全正确, 1=部分正确, 0=错误)
    """
    expect_type = test_item.get("expect_type", "")
    expected_ct = EXPECT_TYPE_MAP.get(expect_type, "simple")

    # 期望自然语言的（如 query）
    if expected_ct == "natural_language":
        if parsed_json is None:
            return 2, "自然语言回复（正确）"
        else:
            return 0, f"应自然语言回复，输出了 JSON"

    # 期望 JSON 但输出非 JSON
    if parsed_json is None:
        return 0, f"期望 command_type={expected_ct}，输出非 JSON"

    actual_ct = parsed_json.get("command_type", "simple")

    # ── command_type 正确性 ──
    ct_match = actual_ct == expected_ct

    # 特殊宽松：complex 类型可能是 condition 或 timer
    if expect_type == "complex" and actual_ct in ("condition", "timer"):
        ct_match = True
    # implicit_condition 也接受 condition
    if expect_type == "implicit_condition" and actual_ct == "condition":
        ct_match = True

    # ── 关键字段检查 ──
    details = []
    field_ok = True

    if actual_ct == "simple":
        event = parsed_json.get("event", "")
        expect_event = test_item.get("expect_event", "")
        if event == expect_event:
            details.append(f"event={event} ✓")
        elif expect_event in event:
            details.append(f"event={event} ≈{expect_event} (部分匹配)")
            field_ok = False
        else:
            details.append(f"event={event} ✗ 期望={expect_event}")
            field_ok = False

    elif actual_ct == "chain":
        actions = parsed_json.get("actions", [])
        action_events = [a.get("event", "") for a in actions]
        expect_events = test_item.get("expect_events", [test_item.get("expect_event", "")])
        matched = set(action_events) & set(expect_events)
        if matched:
            details.append(f"actions={action_events}，匹配={matched}")
            field_ok = len(matched) == len(expect_events)
        else:
            details.append(f"actions={action_events} ✗ 期望含{expect_events}")
            field_ok = False

    elif actual_ct == "timer":
        actions = parsed_json.get("actions", [])
        action_events = [a.get("event", "") for a in actions]
        expect_event = test_item.get("expect_event", "")
        has_event = expect_event in action_events if action_events else True
        has_time = "trigger_time" in parsed_json
        details.append(f"event={'✓' if has_event else '✗'} time={'✓' if has_time else '✗'}")
        field_ok = has_event and has_time

    elif actual_ct == "condition":
        actions = parsed_json.get("actions", [])
        action_events = [a.get("event", "") for a in actions]
        expect_event = test_item.get("expect_event", "")
        has_event = expect_event in action_events if action_events else True
        has_conditions = "conditions" in parsed_json and len(parsed_json["conditions"]) > 0
        details.append(f"event={'✓' if has_event else '✗'} condition={'✓' if has_conditions else '✗'}")
        field_ok = has_event and has_conditions

    elif actual_ct == "delay":
        actions = parsed_json.get("actions", [])
        action_events = [a.get("event", "") for a in actions]
        expect_event = test_item.get("expect_event", "")
        has_event = expect_event in action_events if action_events else True
        has_delay = "delay_minutes" in parsed_json
        details.append(f"event={'✓' if has_event else '✗'} delay={'✓' if has_delay else '✗'}")
        field_ok = has_event and has_delay

    elif actual_ct == "cancel":
        has_target = "target" in parsed_json
        details.append(f"target={'✓' if has_target else '✗'}")
        field_ok = has_target

    # ── 综合评分 ──
    if ct_match and field_ok:
        return 2, f"command_type={actual_ct} ✓ | {'; '.join(details)}"
    elif ct_match:
        return 1, f"command_type={actual_ct} ✓ | {'; '.join(details)}"
    elif field_ok:
        return 1, f"command_type={actual_ct} ✗(期望{expected_ct}) | {'; '.join(details)}"
    else:
        return 0, f"command_type={actual_ct} ✗(期望{expected_ct}) | {'; '.join(details)}"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", action="store_true", help="使用原始基座")
    parser.add_argument("--temp", type=float, default=0.3, help="temperature")
    args = parser.parse_args()

    # 加载模型
    print("=" * 60)
    print("  复杂场景测试 v2（支持 command_type 评分）")
    print("=" * 60)
    model, tokenizer = load_model(use_base=args.base)

    # 加载测试集
    SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
    test_path = os.path.join(SCRIPT_DIR, "test_complex_scenarios.json")
    with open(test_path, "r", encoding="utf-8") as f:
        tests = json.load(f)

    # 按分类分组
    categories = {}
    for t in tests:
        cat = t["category"]
        categories.setdefault(cat, []).append(t)

    # 逐类测试
    results = []
    for cat, items in categories.items():
        print(f"\n{'─' * 60}")
        print(f"  [{cat}] ({len(items)} 条)")
        print(f"{'─' * 60}")

        for t in items:
            try:
                raw = generate(model, tokenizer, t["input"], args.temp)
                parsed = extract_json(raw)
                score, detail = evaluate_result(t, parsed, raw)
            except Exception as e:
                raw = f"[ERROR] {e}"
                parsed = None
                score, detail = 0, f"推理异常: {e}"

            # 图标
            if score == 2:
                icon = "✅"
            elif score == 1:
                icon = "🔶"
            else:
                icon = "❌"

            print(f"\n  {icon} [{score}/2] 输入: {t['input']}")
            print(f"       期望: {t['expect_type']} | {t.get('note', '')}")
            print(f"       评估: {detail}")
            if parsed:
                print(f"       输出: {json.dumps(parsed, ensure_ascii=False)}")
            else:
                out_preview = raw[:150].replace('\n', ' ')
                print(f"       输出: {out_preview}{'...' if len(raw) > 150 else ''}")

            results.append({
                "category": cat,
                "input": t["input"],
                "expect_type": t["expect_type"],
                "score": score,
                "detail": detail,
                "output": raw,
                "parsed": parsed,
            })

    # ── 汇总统计 ──
    print(f"\n{'=' * 60}")
    print(f"  测试结果汇总 ({len(results)} 条)")
    print(f"{'=' * 60}")

    # 按分类统计
    for cat in categories:
        cat_results = [r for r in results if r["category"] == cat]
        s2 = sum(1 for r in cat_results if r["score"] == 2)
        s1 = sum(1 for r in cat_results if r["score"] == 1)
        s0 = sum(1 for r in cat_results if r["score"] == 0)
        total = len(cat_results)
        pct = (s2 * 100 + s1 * 50) / (total * 100) * 100
        print(f"  {cat:20} | ✅{s2:2} | 🔶{s1:2} | ❌{s0:2} | 得分: {pct:5.1f}%")

    # 总计
    total = len(results)
    total_s2 = sum(1 for r in results if r["score"] == 2)
    total_s1 = sum(1 for r in results if r["score"] == 1)
    total_s0 = sum(1 for r in results if r["score"] == 0)
    total_pct = (total_s2 * 100 + total_s1 * 50) / (total * 100) * 100
    print(f"  {'─' * 20}┼─────┼─────┼─────┼─────────")
    print(f"  {'总计':20} | ✅{total_s2:2} | 🔶{total_s1:2} | ❌{total_s0:2} | 得分: {total_pct:5.1f}%")

    # 失败项汇总
    fails = [r for r in results if r["score"] == 0]
    if fails:
        print(f"\n  ── ❌ 失败项 ({len(fails)} 条) ──")
        for r in fails:
            print(f"  • [{r['category']}] {r['input']}")
            print(f"    期望: {r['expect_type']} → {r['detail']}")

    # 保存结果
    out_path = os.path.join(SCRIPT_DIR, "test_complex_results.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    print(f"\n[INFO] 详细结果已保存: {out_path}")


if __name__ == "__main__":
    main()
