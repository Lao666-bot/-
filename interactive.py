# -*- coding: utf-8 -*-
"""
智能家居事件驱动交互系统 — 三层路由架构
==========================================
Layer 1: TextCNN (~2ms)   — 高置信度意图分类，直接执行
Layer 2: Qwen-0.8B (~200ms) — 模糊指令/上下文推理/日常对话
Layer 3: 云端大模型 (~600ms) — 开放域/联网搜索/复杂规划

用法：
    python interactive.py           # DRY-RUN 模式（仅解析，不执行脚本）
    python interactive.py --exec    # EXEC 模式（真实调用脚本）
    python interactive.py --gen-stubs  # 生成示例脚本模板
    python interactive.py --l1-only   # 只用 TextCNN（板子模式）
"""

import os
import sys
import json
import re
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

from skill_executor import EventBus, load_registry, generate_stubs
from cloud_service import CloudService
from textcnn_infer import TextCNNInference

# ── 路径配置 ──
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "Qwen3.5-0.8B")
LORA_PATH = os.path.join(BASE_DIR, "smart_home_lora", "lora_adapter")
MERGED_PATH = os.path.join(BASE_DIR, "smart_home_lora", "merged_model")
REGISTRY_PATH = os.path.join(BASE_DIR, "event_registry.json")
SCRIPTS_DIR = os.path.join(BASE_DIR, "scripts")

# ── 路由阈值配置 ──
TEXTCNN_HIGH_CONF = 0.85     # >= 此值直接执行，不走 Layer 2
TEXTCNN_LOW_CONF = 0.20      # <= 此值判定为 null，也不走 Layer 2，直接去 Layer 3
# 0.40 ~ 0.85 之间 → 走 Layer 2 (0.8B) 做进一步判断


# ── Layer 2 的 System Prompt（0.8B 兜底） ──
LAYER2_SYSTEM_PROMPT = (
    "你是智能家居控制的中层理解引擎。处理 TextCNN 无法确定的模糊指令。\n"
    "只输出 JSON，不输出其他文字。\n"
    "\n"
    "你的职责：\n"
    "1. 模糊/隐含意图推理（如\"好冷\"→开空调制热，\"太暗了\"→开灯）\n"
    "2. 上下文理解（如上文提到空调，用户说\"关了\"→关空调）\n"
    "3. 日常小对话/简单问答（如\"几点了\"→用自然语言回复）\n"
    "4. 补货/采购推理（如\"鸡蛋没了\"→记录到购物清单）\n"
    "\n"
    "【设备控制判断】\n"
    "用户的话是否要控制/调节以下设备：灯光、空调、窗帘、电视、音响、风扇、加湿器、净化器、扫地机器人？\n"
    "- 是 → 输出对应事件 JSON\n"
    "- 否 → 输出 {\"event\": null, \"reason\": \"简短原因\"}\n"
    "\n"
    "【事件格式】\n"
    "A类（固定参数）：tv_on, tv_off, ac_off, curtain_on, curtain_off, "
    "speaker_play, speaker_pause, speaker_stop, speaker_next, speaker_prev, "
    "robot_start, robot_charge, fan_on, fan_off, humidifier_on, humidifier_off, purifier_on, purifier_off\n"
    "B类（有参数槽位）：\n"
    "  light_on, light_off, light_set_brightness, light_set_color\n"
    "  ac_on_cool, ac_on_heat, ac_set_temp, ac_set_mode, ac_set_fan\n"
    "  curtain_set_position, speaker_set_volume, tv_set_channel, tv_set_volume\n"
    "  robot_set_area, fan_set_speed, humidifier_set_level, purifier_set_speed\n"
    "场景：scene_home, scene_away, scene_sleep, scene_movie, scene_reading\n"
    "\n"
    "【输出示例】\n"
    "用户: 好冷啊 → {\"event\": \"ac_on_heat\"}\n"
    "用户: 你好 → {\"event\": null, \"reason\": \"问候\"}\n"
    "用户: 今天天气如何 → {\"event\": null, \"reason\": \"需要联网查天气\"}\n"
)


def load_model():
    """自动检测可用模型并加载。"""
    if not torch.cuda.is_available():
        print("[错误] CUDA 不可用！请确保使用 llm_micro 环境。")
        sys.exit(1)
    print(f"[INFO] GPU: {torch.cuda.get_device_name(0)}")

    if os.path.isdir(MERGED_PATH):
        path = MERGED_PATH
        print(f"[INFO] 加载合并模型: {path}")
        tokenizer = AutoTokenizer.from_pretrained(path, trust_remote_code=True)
        model = AutoModelForCausalLM.from_pretrained(
            path, torch_dtype=torch.float16, device_map="auto", trust_remote_code=True
        )
    elif os.path.isdir(LORA_PATH):
        print(f"[INFO] 加载基座 + LoRA")
        tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH, trust_remote_code=True)
        model = AutoModelForCausalLM.from_pretrained(
            MODEL_PATH, torch_dtype=torch.float16, device_map="auto", trust_remote_code=True
        )
        model = PeftModel.from_pretrained(model, LORA_PATH)
    else:
        print("[错误] 没有找到训练好的模型！")
        print(f"       需要: {MERGED_PATH} 或 {LORA_PATH}")
        sys.exit(1)

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    print("[INFO] 模型加载完成\n")
    return model, tokenizer


def parse_json(text: str) -> dict:
    """从模型输出中提取 JSON（容错处理）。"""
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass

    match = re.search(r'\{[^{}]*\}', text, re.DOTALL)
    if match:
        try:
            return json.loads(match.group())
        except json.JSONDecodeError:
            pass

    match = re.search(r'```(?:json)?\s*(\{.*?\})\s*```', text, re.DOTALL)
    if match:
        try:
            return json.loads(match.group(1))
        except json.JSONDecodeError:
            pass

    return {"event": None}


def main():
    args = sys.argv[1:]
    dry_run = "--exec" not in args
    l1_only = "--l1-only" in args

    # ── 初始化 EventBus + 加载注册表 ──
    bus = EventBus(dry_run=dry_run)
    load_registry(bus, REGISTRY_PATH)

    if "--gen-stubs" in args:
        print("[INFO] 生成示例脚本模板...")
        generate_stubs(SCRIPTS_DIR, REGISTRY_PATH)
        return

    # ── 三层架构初始化 ──
    print("=" * 60)
    print("  智能家居三层路由系统")
    print(f"  模式: {'DRY-RUN (仅解析)' if dry_run else 'EXEC (真实执行)'}")
    if l1_only:
        print("  模式: L1-ONLY (仅 TextCNN，无 0.8B/云端)")
    print(f"  注册表: {REGISTRY_PATH}")
    print("=" * 60)

    # Layer 1: TextCNN (始终加载)
    textcnn = TextCNNInference()

    # Layer 2: 0.8B (可选)
    model, tokenizer = None, None
    if not l1_only:
        model, tokenizer = load_model()

    # Layer 3: 云端大模型
    cloud_service = CloudService()

    # ── 交互 ──
    print("=" * 60)
    print("  三层路由:")
    print("    L1: TextCNN  (~2ms)   — 高置信度 → 直接执行")
    print("    L2: Qwen-0.8B (~200ms) — 模糊指令 → 推理兜底")
    print("    L3: 云端大模型 (~600ms) — 开放域 → 终极兜底")
    print()
    print("  命令:")
    print("    直接输入           → L1→L2→L3 自动路由")
    print("    :q / quit          → 退出")
    print("    :events            → 列出所有已注册事件")
    print("    :layer1            → 查看当前 L1 路由详情")
    print("    :t <0.0-2.0>      → 调整 temperature (默认 0.3)")
    print("    :raw               → 显示模型原始输出")
    print("    :exec / :dry-run   → 切换执行/预览模式")
    print("    :reset             → 清除对话历史")
    print("=" * 60)

    temperature = 0.3
    show_raw = False
    chat_history = []
    layer2_history = []  # 0.8B 的独立对话历史

    while True:
        try:
            user_input = input("\n你: ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\n再见！")
            break

        if not user_input:
            continue

        # ── 内置命令 ──
        if user_input.lower() in (":q", "quit", "exit"):
            print("再见！")
            break

        if user_input == ":events":
            bus.list_events()
            continue

        if user_input == ":layer1":
            details = textcnn.predict_with_details(user_input, top_k=5)
            print(f"\n  输入: {user_input}")
            for i, d in enumerate(details):
                marker = " ← 选中" if i == 0 else ""
                print(f"    L1 #{i+1}: {d['event']:<25} 置信度: {d['confidence']:.3f}{marker}")
            if details[0]["event"] is not None and details[0]["confidence"] >= TEXTCNN_HIGH_CONF:
                print(f"\n  → 路由: L1 直接执行 (置信度 >= {TEXTCNN_HIGH_CONF})")
            elif details[0]["confidence"] <= TEXTCNN_LOW_CONF:
                print(f"\n  → 路由: L3 云端 (置信度 <= {TEXTCNN_LOW_CONF})")
            else:
                print(f"\n  → 路由: L2 0.8B 兜底 (置信度 {TEXTCNN_LOW_CONF}~{TEXTCNN_HIGH_CONF})")
            continue

        if user_input == ":raw":
            show_raw = not show_raw
            print(f"[INFO] 原始输出: {'开' if show_raw else '关'}")
            continue

        if user_input == ":exec":
            dry_run = False
            bus.dry_run = False
            print("[INFO] EXEC 模式")
            continue

        if user_input == ":dry-run":
            dry_run = True
            bus.dry_run = True
            print("[INFO] DRY-RUN 模式")
            continue

        if user_input == ":reset":
            chat_history.clear()
            layer2_history.clear()
            print("[INFO] 对话历史已清除")
            continue

        if user_input.startswith(":t "):
            try:
                temperature = float(user_input[3:].strip())
                print(f"[INFO] temperature = {temperature}")
            except ValueError:
                print("[错误] 必须是数字，例如 :t 0.3")
            continue

        # 动态注册等命令保持原有逻辑
        if user_input.startswith(":register ") or user_input.startswith(":scene ") or user_input.startswith(":unregister ") or user_input == ":gen-stubs":
            # 原有动态注册逻辑
            if user_input.startswith(":register "):
                parts = user_input[10:].strip().split()
                if len(parts) < 2:
                    print("[用法] :register <事件名> <脚本路径> [描述] [--save]")
                    continue
                event_name = parts[0]
                script_path = parts[1]
                event_type = "A"
                slots = {}
                inherit_slots = []
                save = False
                desc_parts = []
                for p in parts[2:]:
                    if p == "--save": save = True
                    elif p == "--type": pass
                    elif p in ("A", "B") and event_type == "A" and "--type" in parts: event_type = p
                    elif p.startswith("--slots="):
                        for kv in p[8:].split(","):
                            if "=" in kv: k, v = kv.split("=", 1); slots[k] = {"default": v}
                    elif p.startswith("--inherit="): inherit_slots = p[10:].split(",")
                    elif not p.startswith("--"): desc_parts.append(p)
                desc = " ".join(desc_parts)
                bus.register_event(event_name, script_path, desc, event_type, slots, inherit_slots, save=save)
                continue

            if user_input.startswith(":scene "):
                parts = user_input[7:].strip().split()
                if len(parts) < 2:
                    print("[用法] :scene <场景名> <子事件1,子事件2,...> [--save]")
                    continue
                scene_name = parts[0]
                sub_events = [e.strip() for e in parts[1].split(",")]
                save = "--save" in parts
                bus.register_scene(scene_name, sub_events, save=save)
                continue

            if user_input.startswith(":unregister "):
                event_name = user_input[13:].strip()
                bus.unregister_event(event_name)
                continue

            if user_input == ":gen-stubs":
                generate_stubs(SCRIPTS_DIR, REGISTRY_PATH)
                continue

        # ═══════════════════════════════════════════
        #  三层路由核心
        # ═══════════════════════════════════════════
        try:
            # ── Layer 1: TextCNN 快速分类 ──
            l1_result = textcnn.predict(user_input)
            l1_event = l1_result.get("event")
            l1_conf = l1_result.get("confidence", 0)

            if show_raw:
                print(f"[L1 TextCNN] event={l1_event}, confidence={l1_conf:.3f}")

            # ── 快速路径 1: 高置信度 null → L3 云端（TextCNN 非常确定是无关指令） ──
            if l1_event is None and l1_conf >= TEXTCNN_HIGH_CONF:
                print(f"[路由] L1 TextCNN null (置信度 {l1_conf:.2f} >= {TEXTCNN_HIGH_CONF}) → L3 云端")
                if l1_only:
                    print(f"  [L1-ONLY] TextCNN 判定 null，无 L2/L3")
                    continue
                cloud_reply = cloud_service.ask(user_input)
                print(f"\n  [L3 云端回复] {cloud_reply}")
                continue

            # ── 快速路径 2: 高置信度有效事件 → 直接执行 ──
            if l1_event is not None and l1_conf >= TEXTCNN_HIGH_CONF:
                action = {"event": l1_event}
                print(f"[路由] L1 TextCNN (置信度 {l1_conf:.2f} >= {TEXTCNN_HIGH_CONF}) → 直接执行")

                valid, reason = bus.validate_action(action)
                if not valid:
                    print(f"[白名单拦截] {reason}")
                    continue

                bus.dispatch(action)
                continue

            # ── 低置信度 → L3 云端（TextCNN 完全不确定） ──
            if l1_conf <= TEXTCNN_LOW_CONF:
                print(f"[路由] L1 置信度 {l1_conf:.2f} <= {TEXTCNN_LOW_CONF} → L3 云端")
                if l1_only:
                    print(f"  [L1-ONLY] TextCNN 不确定，无 L2/L3。结果: event={l1_event}")
                    continue
                cloud_reply = cloud_service.ask(user_input)
                print(f"\n  [L3 云端回复] {cloud_reply}")
                continue

            # ── L1 中等置信度 → L2 0.8B 兜底 ──
            if l1_only:
                # 无 L2，直接用 L1 结果
                if l1_event is not None:
                    action = {"event": l1_event}
                    valid, reason = bus.validate_action(action)
                    if valid:
                        bus.dispatch(action)
                        continue
                    print(f"[白名单拦截] {reason}")
                else:
                    print(f"[L1 结果] event=null, 无 L2/L3 兜底")
                continue

            print(f"[路由] L1 置信度 {l1_conf:.2f} → L2 0.8B 推理...")

            # ── Layer 2: 0.8B 推理 ──
            layer2_history.append({"role": "user", "content": user_input})
            messages = [{"role": "system", "content": LAYER2_SYSTEM_PROMPT}] + layer2_history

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
            raw_output = tokenizer.decode(new_tokens, skip_special_tokens=True).strip()

            if show_raw:
                print(f"[L2 原始输出] {raw_output}")

            action = parse_json(raw_output)
            print(f"[JSON] {json.dumps(action, ensure_ascii=False, indent=2)}")

            # ── 白名单校验 ──
            valid, reason = bus.validate_action(action)
            if not valid:
                print(f"[白名单拦截] {reason}")
                layer2_history.append({"role": "assistant", "content": raw_output})
                continue

            event = action.get("event")

            if event is not None and event != "null":
                # L2 识别出设备控制事件 → 执行
                print(f"[路由] L2 0.8B 识别到控制事件 → 执行")
                bus.dispatch(action)
                layer2_history.append({"role": "assistant", "content": raw_output})
            else:
                # L2 也无法处理 → 上报 L3 云端
                print(f"[路由] L2 0.8B 无法处理 (reason: {action.get('reason', 'null')}) → L3 云端")
                cloud_reply = cloud_service.ask(user_input)
                print(f"\n  [L3 云端回复] {cloud_reply}")
                layer2_history.append({"role": "assistant", "content": raw_output})

        except Exception as e:
            print(f"[错误] 推理失败: {e}")
            import traceback
            traceback.print_exc()


if __name__ == "__main__":
    main()
