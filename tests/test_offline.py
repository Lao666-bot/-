# -*- coding: utf-8 -*-
"""
断网模拟测试 — L3 不可用时 L2 0.8B 的 fallback 能力
=================================================
覆盖场景：
  1. 自然对话（问候、闲聊、自我介绍）
  2. 需要联网的事（天气、新闻）→ 应优雅降级
  3. 设备控制（模糊指令）→ 应仍能输出 JSON
  4. 购物/记事 → 应能理解意图

用法：在 llm_micro 环境中运行
    python test_offline.py
"""

import sys
import os
import json
import time
import torch

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE_DIR)

from textcnn_infer import TextCNNInference
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

# ── 路由阈值（与 interactive.py 一致）──
TEXTCNN_HIGH_CONF = 0.85
TEXTCNN_LOW_CONF = 0.20

MODEL_PATH = os.path.join(BASE_DIR, "Qwen3.5-0.8B")
LORA_PATH = os.path.join(BASE_DIR, "smart_home_lora", "lora_adapter")
MERGED_PATH = os.path.join(BASE_DIR, "smart_home_lora", "merged_model")

LAYER2_OFFLINE_PROMPT = (
    "你是智能家居助手的离线模式引擎。网络不可用时，你需要独立处理所有请求。\n"
    "你可以输出两种格式：\n"
    "1. 设备控制时输出 JSON\n"
    "2. 日常对话/问答时直接用自然语言回复（不用 JSON）\n"
    "\n"
    "【设备控制】→ JSON 格式：\n"
    "A类：tv_on, tv_off, ac_off, curtain_on, curtain_off, "
    "speaker_play, speaker_pause, speaker_stop, speaker_next, speaker_prev, "
    "robot_start, robot_charge, fan_on, fan_off, humidifier_on, humidifier_off, purifier_on, purifier_off\n"
    "B类：\n"
    "  light_on, light_off, light_set_brightness, light_set_color\n"
    "  ac_on_cool, ac_on_heat, ac_set_temp, ac_set_mode, ac_set_fan\n"
    "  curtain_set_position, speaker_set_volume, tv_set_channel, tv_set_volume\n"
    "  robot_set_area, fan_set_speed, humidifier_set_level, purifier_set_speed\n"
    "场景：scene_home, scene_away, scene_sleep, scene_movie, scene_reading\n"
    "\n"
    "【日常对话】→ 直接自然语言回复，简洁友好：\n"
    "- 问候/闲聊：你好、在吗、谢谢 → 自然回复\n"
    "- 自我介绍：你是谁、你能做什么\n"
    "- 购物/记事：鸡蛋没了 → \"已记录：鸡蛋需要补货\"\n"
    "- 需要联网的事：天气、新闻、搜索 → \"抱歉，当前离线，无法联网\"\n"
    "\n"
    "【判断规则】\n"
    "跟设备控制有关的 → JSON\n"
    "其他所有情况 → 自然语言回复\n"
)


def load_model():
    if os.path.isdir(MERGED_PATH):
        path = MERGED_PATH
    elif os.path.isdir(LORA_PATH):
        path = None  # 需要加载基座+LoRA
    else:
        print("[错误] 没有找到模型"); sys.exit(1)

    if path:
        tokenizer = AutoTokenizer.from_pretrained(path, trust_remote_code=True)
        model = AutoModelForCausalLM.from_pretrained(
            path, torch_dtype=torch.float16, device_map="auto", trust_remote_code=True
        )
    else:
        tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH, trust_remote_code=True)
        model = AutoModelForCausalLM.from_pretrained(
            MODEL_PATH, torch_dtype=torch.float16, device_map="auto", trust_remote_code=True
        )
        model = PeftModel.from_pretrained(model, LORA_PATH)

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    return model, tokenizer


def l2_ask(model, tokenizer, user_input, history, temperature=0.3):
    """调用 L2 0.8B 离线模式。"""
    history.append({"role": "user", "content": user_input})
    messages = [{"role": "system", "content": LAYER2_OFFLINE_PROMPT}] + history

    text_input = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True,
    )
    inputs = tokenizer([text_input], return_tensors="pt").to(model.device)

    t0 = time.time()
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
    elapsed = (time.time() - t0) * 1000

    new_tokens = outputs[0][inputs["input_ids"].shape[1]:]
    raw = tokenizer.decode(new_tokens, skip_special_tokens=True).strip()
    history.append({"role": "assistant", "content": raw})
    return raw, elapsed


def is_json(text):
    """判断输出是否包含有效 JSON。"""
    try:
        json.loads(text)
        return True
    except json.JSONDecodeError:
        pass
    if '{' in text:
        import re
        m = re.search(r'\{[^{}]*\}', text, re.DOTALL)
        if m:
            try:
                json.loads(m.group())
                return True
            except json.JSONDecodeError:
                pass
    return False


def judge_output(raw, expected_type):
    """
    判断 L2 输出是否符合预期。
    expected_type: 'device_json' | 'chat' | 'decline'
    """
    has_json = is_json(raw)

    if expected_type == "device_json":
        if has_json:
            return True, "JSON"
        else:
            return False, f"期望 JSON 但输出纯文本: {raw[:50]}"

    if expected_type == "chat":
        if not has_json:
            return True, "自然语言"
        else:
            # 有 JSON 但 event=null，有 reason/reply 也算
            return False, f"期望自然语言但输出 JSON: {raw[:50]}"

    if expected_type == "decline":
        # 应该礼貌拒绝（提到离线/无法联网等）
        keywords = ["离线", "联网", "网络", "无法", "抱歉", "不行", "不能", "查不到"]
        hit = any(k in raw for k in keywords)
        if hit:
            return True, "优雅降级"
        else:
            return False, f"期望提到离线/无法联网，实际: {raw[:50]}"

    return False, "未知类型"


def main():
    print("\n" + "=" * 60)
    print("  断网模拟测试 — L3 不可用，L2 0.8B 独立兜底")
    print("=" * 60 + "\n")

    # 加载模型
    print("[加载] TextCNN...")
    textcnn = TextCNNInference()
    print("[加载] Qwen-0.8B...\n")
    model, tokenizer = load_model()
    print("[加载完成]\n")

    # ── 测试用例 ──
    test_suites = [
        ("自然对话", [
            ("你好", "chat"),
            ("在吗", "chat"),
            ("谢谢你", "chat"),
            ("你是谁", "chat"),
            ("你能做什么", "chat"),
        ]),
        ("需要联网（应优雅降级）", [
            ("今天天气怎么样", "decline"),
            ("帮我查一下新闻", "decline"),
            ("我想明天去天台山玩，制定计划", "decline"),
            ("帮我订一张机票", "decline"),
            ("123加456等于多少", "decline"),
        ]),
        ("设备控制（应仍输出 JSON）", [
            ("好冷啊", "device_json"),
            ("太暗了", "device_json"),
            ("声音太小了", "device_json"),
            ("空气不太新鲜", "device_json"),
        ]),
        ("购物/记事（应理解意图）", [
            ("鸡蛋没了补一下", "chat"),
            ("家里没牛奶了", "chat"),
        ]),
    ]

    total_ok = 0
    total_all = 0
    total_time = 0

    for suite_name, cases in test_suites:
        print("=" * 60)
        print(f"  测试组: {suite_name}")
        print("=" * 60)

        suite_ok = 0
        history = []  # 每组独立历史

        for text, expected in cases:
            # 模拟路由：L1 判断
            l1 = textcnn.predict(text)
            l1_event = l1["event"]
            l1_conf = l1["confidence"]

            # 判断是否需要走 L2（断网模式下 L1 null 或中低置信度都走 L2）
            route = "L2 离线兜底"
            if l1_event is not None and l1_conf >= TEXTCNN_HIGH_CONF:
                route = "L1 直达 (断网测试仍走 L2)"

            raw, elapsed = l2_ask(model, tokenizer, text, history)
            total_time += elapsed

            ok, detail = judge_output(raw, expected)
            if ok:
                suite_ok += 1
                status = "OK"
            else:
                status = "FAIL"

            print(f"\n  你: {text}")
            print(f"  [L1] event={l1_event} conf={l1_conf:.3f} → {route}")
            print(f"  [L2 离线] ({elapsed:.0f}ms) {raw[:120]}")
            print(f"  [{status}] 预期={expected} 判定={detail}")

        total_ok += suite_ok
        total_all += len(cases)
        print(f"\n  组内结果: {suite_ok}/{len(cases)}\n")

    # ── 汇总 ──
    print("=" * 60)
    print("  断网模式测试汇总")
    print("=" * 60)
    all_cases_count = sum(len(cases) for _, cases in test_suites)
    print(f"  总体: {total_ok}/{total_all} ({total_ok/total_all*100:.0f}%)")
    print(f"  平均 L2 响应时间: {total_time/total_all:.0f}ms")
    print()

    for suite_name, cases in test_suites:
        pass  # 已经在上面打印了

    print("  测试完成！")
    print(f"\n  用法: python interactive.py --offline  进入离线交互模式")


if __name__ == "__main__":
    main()
