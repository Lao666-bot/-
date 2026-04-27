# -*- coding: utf-8 -*-
"""
智能家居事件驱动交互系统 — 四层路由架构
==========================================
Layer 0: 预过滤 (~0ms)      — 复杂指令关键词检测，直跳 L2
Layer 1: TextCNN (~2ms)      — 高置信度意图分类，直接执行
Layer 1.5: 闲聊预过滤 (~0ms)  — 关键词判断非家居话题，直跳 L3
Layer 2: Qwen-0.8B (~200ms)  — 模糊指令/上下文推理/日常对话
Layer 2.5: 调度引擎          — timer/condition/delay/chain 分发
Layer 3: 云端大模型 (~600ms)  — 开放域/联网搜索/复杂规划

用法：
    python interactive.py           # DRY-RUN 模式（仅解析，不执行脚本）
    python interactive.py --exec    # EXEC 模式（真实调用脚本）
    python interactive.py --gen-stubs  # 生成示例脚本模板
    python interactive.py --l1-only   # 只用 TextCNN（板子模式）

架构注意：
    当前整个系统为同步阻塞架构（while True + input() + subprocess.run）。
    如需改造为 WebSocket Server（用于局域网多客户端接入），需将核心路由逻辑
    重构为 asyncio，并将 skill_executor._invoke_script 改为 async 调用。
    建议改造时保持 L0-L2 路由逻辑不变，仅替换 I/O 层。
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
from scheduler import Scheduler, CommandParser
from ha_client import create_client
from ha_executor import HAExecutor
from device_manager import load_device_manager

# ── 路径配置 ──
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "Qwen3.5-0.8B")
LORA_PATH = os.path.join(BASE_DIR, "smart_home_lora", "lora_adapter")
MERGED_PATH = os.path.join(BASE_DIR, "smart_home_lora", "merged_model")
REGISTRY_PATH = os.path.join(BASE_DIR, "event_registry.json")
SCRIPTS_DIR = os.path.join(BASE_DIR, "scripts")
DEVICE_ALIASES_PATH = os.path.join(BASE_DIR, "device_aliases.json")

# ── 路由阈值配置 ──
TEXTCNN_HIGH_CONF = 0.85     # >= 此值直接执行，不走 Layer 2
TEXTCNN_LOW_CONF = 0.20      # <= 此值判定为 null，也不走 Layer 2，直接去 Layer 3
# 0.40 ~ 0.85 之间 → 走 Layer 2 (0.8B) 做进一步判断

# ── L2 对话历史配置 ──
MAX_LAYER2_HISTORY = 20      # L2 对话历史最大轮数（每轮 = user + assistant）


# ── Layer 2 的 System Prompt（精简版——与训练/测试一致）──
LAYER2_SYSTEM_PROMPT = (
    "你是智能家居助手。根据用户输入判断意图并输出对应格式：\n"
    "1. 设备控制相关 → 输出 JSON，必须包含 command_type 字段\n"
    "   command_type 可选值：simple / chain / timer / condition / delay / cancel\n"
    "2. 非设备控制（日常对话、闲聊、问询等）→ 用自然语言直接回复\n"
    "约束：只输出用户明确提到的设备动作，不要推断或添加用户未提及的设备。"
    "用户未指定房间时不要填写 room 参数。"
    "如果对是否该控制设备有怀疑，优先选择自然语言回复"
)

# ── L2 离线模式使用与在线相同的混合 Prompt ──
LAYER2_OFFLINE_PROMPT = LAYER2_SYSTEM_PROMPT


# ═══════════════════════════════════════════════════════
#  L0 预过滤 — 关键词/正则快速分流 (~0ms)
# ═══════════════════════════════════════════════════════
# 命中任意规则 → 跳过 TextCNN，直接进入 L2 0.8B

L0_PATTERNS = [
    # 条件触发: 如果/那么/要是/一旦/当...的时候
    (r'(?:如果|假如|要是|一旦|假若|万一|假设)\b.*?(?:就|则|那么|的话)', "条件触发"),
    (r'当\b.*?(?:时|的时候|后)\b.*?(?:就|自动|帮我)', "条件触发"),
    (r'(?:温度|湿度|pm2\.?5|空气质量|下雨|下雪|刮风|晴天)\b.*?(?:就|则|自动|帮我|开|关)', "条件触发"),
    # 时间触发: 几点/每天/周一到周五/工作日
    (r'(?:每天|每日|每天早上|每天晚上|每天中午|每天下午)\b', "时间触发"),
    (r'(?:周[一二三四五六七日]|工作日|周末|节假日|工作日)\b.*?(?:[早晚上下]午|点)', "时间触发"),
    (r'(?:早上|上午|中午|下午|晚上|夜里|凌晨)\b.{0,6}\d{1,2}\s*点', "时间触发"),
    (r'\d{1,2}\s*(?:点|:|：)\d{0,2}\s*(?:左右|前后|准时|整)?', "时间触发"),
    # 多设备: 并且/同时/然后 + 多个设备关键词
    (r'(?:并且|同时|还有|另外|再|接着|然后|以及)\b.*?(?:灯|空调|窗帘|电视|音响|风扇|加湿器|净化器|机器人)', "多设备"),
    (r'(?:开|关|打开|关闭|调)\b.{1,8}(?:灯|空调|窗帘|电视|音响|风扇|加湿器|净化器|机器人).{1,8}(?:并且|同时|还有|再|然后|接着).{1,8}(?:灯|空调|窗帘|电视|音响|风扇|加湿器|净化器|机器人)', "多设备"),
    # 多设备(无连接词): "开灯关电视" / "关灯关空调" — 动词+设备 出现两次即判定为多设备
    (r'(?:开|关|打开|关闭|调)\s*(?:灯|空调|窗帘|电视|音响|风扇|加湿器|净化器|机器人)\s*(?:开|关|打开|关闭|调)\s*(?:灯|空调|窗帘|电视|音响|风扇|加湿器|净化器|机器人)', "多设备"),
    # 延时: ...分钟后/小时后
    (r'\d+\s*(?:分钟|个小时|小时)\s*(?:后|之后|以后)', "延时任务"),
    (r'(?:过|等|隔)\d+\s*(?:分钟|个小时|小时)\s*(?:再|之后)', "延时任务"),
    # 取消/修改: 取消定时/改一下
    (r'(?:取消|撤回|撤销|删除)\b.*?(?:定时|闹钟|提醒|刚才|上一个|之前的)', "取消/修改"),
    (r'(?:把|将)\b.*?(?:改|调|换成)\b.*?(?:点|分钟|温度|时间)', "取消/修改"),
]

L0_COMPILED = [(re.compile(p, re.IGNORECASE), label) for p, label in L0_PATTERNS]


def l0_prefilter(text: str):
    """L0 预过滤：检测是否包含复杂指令关键词。
    
    Returns:
        (bypass: bool, reason: str)
        bypass=True 表示应跳过 TextCNN，直接进入 L2。
    """
    for pattern, label in L0_COMPILED:
        if pattern.search(text):
            return True, label
    return False, ""


# ═══════════════════════════════════════════════════════
#  L1.5 闲聊预过滤 — 纯关键词判断是否需要 L2 (~0ms)
# ═══════════════════════════════════════════════════════
# 命中 → 明确是闲聊/外部知识，不需要 L2 推理，直跳 L3（或 L2 离线兜底）
# 未命中 → 可能是模糊的家居指令，继续走 L2 推理

# 明确的非家居话题关键词（命中即判定为闲聊/开放域）
CHITCHAT_KEYWORDS = [
    # 旅游/出行
    r'(?:去|到|飞|高铁|动车|自驾|坐飞机|坐火车).{0,6}(?:玩|旅游|旅行|出差)',
    r'(?:旅游|旅行|出游|度假|出差|景点|景区|门票|攻略|好玩)',
    # 外部知识/问答
    r'(?:帮我?|请|能不能|可以).{0,4}(?:做|写|编|翻译|总结|解释|推荐|查|搜|找|讲)',
    r'(?:什么意思|什么是|怎么写|怎么做|怎么算|怎么弄|如何)',
    r'(?:成语|古诗|名人|历史|地理|科学|数学|英语|公式)',
    # 天气（非设备触发时间）
    r'(?:明天|后天|下周|这周|周末).{0,6}(?:天气|温度|几度|下雨|晴天)',
    r'(?:天气预报|穿什么|带伞|要不要带)',
    # 新闻/时事
    r'(?:新闻|热点|最近怎么样|消息)',
    # 健康/生活
    r'(?:感冒|发烧|头痛|肚子疼|不舒服|生病|医院|吃药|晕|不舒服)',
    r'(?:减肥|健身|运动|跑步|游泳|瑜伽)',
    r'(?:菜谱|食谱|做饭|怎么做菜)',
    # 娱乐/闲聊
    r'(?:笑话|故事|歌|电影推荐|游戏|音乐|小说)',
]

CHITCHAT_COMPILED = [re.compile(p) for p in CHITCHAT_KEYWORDS]

# 家居相关关键词（如果命中这些，即使上面闲聊规则命中了，也要走 L2）
HOME_OVERRIDE_KEYWORDS = [
    r'(?:开|关|打开|关闭|调|设置).{0,6}(?:灯|空调|窗帘|电视|音响|风扇|加湿器|净化器|机器人)',
    r'(?:温度|湿度|空调|灯光|窗帘|电视|音响).{0,6}(?:开|关|调|设置)',
    r'(?:几点|什么时候).{0,6}(?:开|关|提醒|叫我|叫醒)',
]

HOME_OVERRIDE_COMPILED = [re.compile(p) for p in HOME_OVERRIDE_KEYWORDS]


def l1_5_chitchat_filter(text: str):
    """L1.5 闲聊预过滤：判断输入是否明确是非家居话题。
    
    Returns:
        is_chitchat: bool  — True 表示明确是闲聊，不需要 L2
    """
    # 先检查是否包含家居关键词（优先级最高）
    for pattern in HOME_OVERRIDE_COMPILED:
        if pattern.search(text):
            return False  # 包含家居关键词，走 L2
    
    # 再检查是否命中闲聊关键词
    for pattern in CHITCHAT_COMPILED:
        if pattern.search(text):
            return True  # 命中闲聊模式
    
    return False  # 模糊地带，走 L2


def load_model(force_base=False):
    """自动检测可用模型并加载。

    Args:
        force_base: 为 True 时跳过 merged_model 和 LoRA，直接加载原始基座。
    """
    if not torch.cuda.is_available():
        print("[错误] CUDA 不可用！请确保使用 llm_micro 环境。")
        sys.exit(1)
    print(f"[INFO] GPU: {torch.cuda.get_device_name(0)}")

    if force_base:
        # ── 强制基座模式：验证 0.8B 原始能力 ──
        if os.path.isdir(MODEL_PATH):
            print(f"[INFO] 强制加载原始基座: {MODEL_PATH}")
            tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH, trust_remote_code=True)
            model = AutoModelForCausalLM.from_pretrained(
                MODEL_PATH, torch_dtype=torch.float16, device_map="auto", trust_remote_code=True
            )
        else:
            print(f"[错误] 基座目录不存在: {MODEL_PATH}")
            sys.exit(1)
    elif os.path.isdir(MERGED_PATH):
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
    """从模型输出中提取 JSON（已废弃，统一使用 CommandParser.parse）。

    NOTE: 此函数仅作为向后兼容保留，实际逻辑已迁移到 scheduler.CommandParser。
    新代码请直接使用 CommandParser.parse(text)。
    """
    from scheduler import CommandParser
    result = CommandParser.parse(text)
    return result if result is not None else {"event": None}


def main():
    args = sys.argv[1:]
    dry_run = "--exec" not in args
    l1_only = "--l1-only" in args
    offline = "--offline" in args  # 断网模式：L3 fallback 到 L2
    use_base = "--base" in args    # 强制加载原始基座（跳过 merged_model / LoRA）
    ha_mode = "--ha" in args       # HA 执行模式

    # ── 初始化 EventBus + 加载注册表 ──
    bus = EventBus(dry_run=dry_run)
    load_registry(bus, REGISTRY_PATH)

    # ── 初始化 L2.5 调度引擎 ──
    scheduler = Scheduler(bus)

    if "--gen-stubs" in args:
        print("[INFO] 生成示例脚本模板...")
        generate_stubs(SCRIPTS_DIR, REGISTRY_PATH)
        return

    # ── HA 初始化 + DeviceManager ──
    ha_executor = None
    ha_connected = False
    device_manager = None

    # 加载设备别名（始终尝试加载，即使不开 HA 也可用于脚本模式）
    device_manager = load_device_manager(DEVICE_ALIASES_PATH)

    if ha_mode:
        ha_client = create_client()
        if ha_client is None:
            print("[HA] 未找到配置，请创建 ha_config.json 或设置 HA_URL/HA_TOKEN 环境变量")
            print("[HA] 已回退到脚本执行模式")
        else:
            ha_executor = HAExecutor(ha_client, bus._registry_data,
                                     device_manager=device_manager)
            ha_connected = ha_executor.check_connectivity()
            if ha_connected:
                bus.set_ha_executor(ha_executor, connected=True)
                # 自动发现：从 HA 拉取实体并合并别名
                device_manager.client = ha_client
                discovered_count = device_manager.auto_discover()
                if discovered_count > 0:
                    device_manager.save_discovered(DEVICE_ALIASES_PATH)
            else:
                print("[HA] 连接失败，已回退到脚本执行模式")

    # ── 注入设备清单到 L2 System Prompt ──
    global LAYER2_SYSTEM_PROMPT, LAYER2_OFFLINE_PROMPT
    device_prompt = device_manager.get_device_prompt_text() if device_manager else ""
    if device_prompt:
        # 追加设备清单到 system prompt，告诉模型用 device 参数指定具体设备
        device_instruction = (
            "\n\n当用户提到具体设备（如\"星星灯\"、\"床头灯\"、\"氛围灯\"等）时，"
            "在 JSON 中添加 \"device\" 字段填写设备名称。\n"
            f"{device_prompt}"
        )
        # 修改全局 LAYER2_SYSTEM_PROMPT（后续每次推理都会带上设备清单）
        LAYER2_SYSTEM_PROMPT = LAYER2_SYSTEM_PROMPT + device_instruction
        LAYER2_OFFLINE_PROMPT = LAYER2_SYSTEM_PROMPT
        print(f"[DeviceManager] 已注入设备清单到 L2 prompt ({len(device_prompt)} 字符)")

    # ── 三层架构初始化 ──
    print("=" * 60)
    print("  智能家居三层路由系统")
    print(f"  模式: {'DRY-RUN (仅解析)' if dry_run else 'EXEC (真实执行)'}")
    if l1_only:
        print("  模式: L1-ONLY (仅 TextCNN，无 0.8B/云端)")
    if offline:
        print("  模式: OFFLINE (断网模拟，L3 不可用，fallback 到 L2)")
    if use_base:
        print("  模式: BASE (加载原始基座，跳过 LoRA 合并模型)")
    if ha_mode:
        print(f"  执行: {'HA API (已连接)' if ha_connected else '脚本 (HA 未连接)'}")
    print(f"  注册表: {REGISTRY_PATH}")
    device_count = len(device_manager.entity_meta) if device_manager else 0
    alias_count = len(device_manager.alias_to_entity) if device_manager else 0
    print(f"  设备: {device_count} 个实体, {alias_count} 条别名")
    print("=" * 60)

    # Layer 1: TextCNN (始终加载)
    textcnn = TextCNNInference()

    # Layer 2: 0.8B (可选)
    model, tokenizer = None, None
    if not l1_only:
        model, tokenizer = load_model(force_base=use_base)

    # Layer 3: 云端大模型
    cloud_service = CloudService()

    # ── 交互 ──
    print("=" * 60)
    print("  三层路由:")
    print("    L0: 预过滤 (~0ms)    — 复杂指令直跳 L2")
    print("    L1: TextCNN (~2ms)   — 高置信度 → 直接执行")
    print("    L1.5: 闲聊预过滤 (~0ms) — 非家居话题直跳 L3")
    print("    L2: Qwen-0.8B (~200ms) — 模糊指令 → 推理兜底")
    print("    L2.5: 调度引擎       — timer/condition/delay/chain")
    print("    L3: 云端大模型 (~600ms) — 开放域 → 终极兜底")
    print()
    print("  命令:")
    print("    直接输入           → L1→L2→L3 自动路由")
    print("    :q / quit          → 退出")
    print("    :events            → 列出所有已注册事件")
    print("    :tasks             → 列出定时/条件/延时任务")
    print("    :layer1            → 查看当前 L1 路由详情")
    print("    :t <0.0-2.0>      → 调整 temperature (默认 0.3)")
    print("    :raw               → 显示模型原始输出")
    print("    :exec / :dry-run   → 切换执行/预览模式")
    print("    :reset             → 清除对话历史")
    print("    :offline           → 切换离线模式 (L3→L2 fallback)")
    print("    :ha / :script      → 切换执行后端 (HA API / 本地脚本)")
    print("    :ha-map            → 查看事件→HA映射表")
    print("    :devices           → 列出所有设备及别名")
    print("    :devices <关键词>  → 搜索设备（如 :devices 星星）")
    print("    :base / :merged    → 切换加载原始基座/合并模型（需重启生效）")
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

        if user_input == ":tasks":
            scheduler.list_tasks()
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

        # ── L2 对话历史裁剪（防内存泄漏）──
        max_history_pairs = MAX_LAYER2_HISTORY * 2  # 每轮 = user + assistant
        if len(layer2_history) > max_history_pairs:
            layer2_history[:] = layer2_history[-max_history_pairs:]

        if user_input == ":offline":
            offline = not offline
            print(f"[INFO] 离线模式: {'开' if offline else '关'} (L3 {'→ L2 fallback' if offline else '恢复正常'})")
            continue

        if user_input == ":ha":
            if ha_executor and ha_connected:
                bus.set_ha_executor(ha_executor, connected=True)
                print("[INFO] 执行后端: HA API")
            else:
                print("[INFO] HA 未连接，无法切换到 HA 模式")
            continue

        if user_input == ":script":
            bus.disable_ha()
            print("[INFO] 执行后端: 本地脚本")
            continue

        if user_input == ":ha-map":
            if ha_executor:
                ha_executor.list_mappings()
            else:
                print("[INFO] HA 执行器未初始化，请用 --ha 启动")
            continue

        if user_input == ":devices" or user_input.startswith(":devices "):
            if device_manager:
                if user_input == ":devices":
                    device_manager.list_all()
                else:
                    keyword = user_input[9:].strip()
                    results = device_manager.search(keyword)
                    if results:
                        print(f"\n  搜索 \"{keyword}\" 匹配 {len(results)} 个结果:")
                        for eid, alias in results[:15]:
                            meta = device_manager.get_entity_meta(eid)
                            room = meta.get("room", "?") if meta else "?"
                            friendly = meta.get("friendly_name", "") if meta else ""
                            print(f"    {alias:<30} → {eid:<40} [{room}] {friendly}")
                    else:
                        print(f"  未找到匹配 \"{keyword}\" 的设备")
            else:
                print("[INFO] 设备管理器未初始化")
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
        #  四层路由核心 (L0 → L1 → L2 → L3)
        # ═══════════════════════════════════════════
        try:
            # ── Layer 0: 预过滤 (~0ms) ──
            l0_bypass, l0_reason = l0_prefilter(user_input)

            # ── L0 bypass: 复杂指令直接进入 L2 ──
            if l0_bypass:
                print(f"[路由] L0 预过滤 ({l0_reason}) → 跳过 TextCNN，直跳 L2 0.8B")
                if l1_only:
                    print(f"[L1-only] 复杂指令无法在 L1-only 模式下处理")
                    continue
                # 直接跳到 L2 入口（跳过所有 L1 分支判断）
                # 不设置 l1_event/l1_conf，走 L2 统一推理

            else:
                # ═══════════════════════════════════════
                #  L1 路由分支（仅当 L0 未拦截时执行）
                # ═══════════════════════════════════════
                l1_result = textcnn.predict(user_input)
                l1_event = l1_result.get("event")
                l1_conf = l1_result.get("confidence", 0)

                if show_raw:
                    print(f"[L1 TextCNN] event={l1_event}, confidence={l1_conf:.3f}")

                # ── 快速路径: 高置信度有效事件 → 结构化匹配 + 直接执行 ──
                if l1_event is not None and l1_conf >= TEXTCNN_HIGH_CONF:
                    action = {"event": l1_event}
                    print(f"[路由] L1 TextCNN (置信度 {l1_conf:.2f} >= {TEXTCNN_HIGH_CONF}) → 直接执行")

                    # L1 结构化增强：用 device_manager 从用户输入中提取设备别名
                    matched_device = None
                    if device_manager:
                        search_results = device_manager.search(user_input)
                        # 提取唯一实体（去重后只匹配一个设备才走增强路径）
                        unique_entities = list(set(eid for eid, _ in search_results))
                        if len(unique_entities) == 1:
                            matched_device = unique_entities[0]
                            matched_alias = search_results[0][1]
                            print(f"  [L1 增强] 设备匹配: \"{matched_alias}\" → {matched_device}")

                    if matched_device:
                        # 命中唯一设备 → 走 scheduler（L2.5）以支持 HAExecutor 的 device 别名解析
                        command = {
                            "command_type": "simple",
                            "event": l1_event,
                            "params": {"device": matched_device},
                        }
                        valid, reason = bus.validate_action(action)
                        if not valid:
                            print(f"[白名单拦截] {reason}")
                            continue
                        print(f"[路由] L1 + device 匹配 → L2.5 scheduler")
                        result = scheduler.dispatch(command)
                        if result["success"]:
                            msg = result["message"]
                            print(f"[OK] {msg}")
                        else:
                            print(f"[FAIL] {result['message']}")
                        continue
                    else:
                        # 无设备匹配 → 原快速路径（bus.dispatch，无 device 参数）
                        valid, reason = bus.validate_action(action)
                        if not valid:
                            print(f"[白名单拦截] {reason}")
                            continue
                        bus.dispatch(action)
                        continue

                # ── 高置信度 null: TextCNN 确认不是设备控制 ──
                if l1_event is None and l1_conf >= TEXTCNN_HIGH_CONF:
                    # L1.5 闲聊预过滤：关键词判断是否需要 L2
                    if l1_5_chitchat_filter(user_input):
                        if offline or l1_only:
                            print(f"[路由] L1 null (置信度 {l1_conf:.2f}) + L1.5 闲聊 → L2 0.8B 离线兜底")
                        else:
                            print(f"[路由] L1 null (置信度 {l1_conf:.2f}) + L1.5 闲聊 → L3 云端")
                            cloud_reply = cloud_service.ask(user_input)
                            print(f"\n  [L3 云端回复] {cloud_reply}")
                            continue
                    else:
                        print(f"[路由] L1 TextCNN null (置信度 {l1_conf:.2f}) → L2 0.8B 推理")
                    # 落入下方 L2 推理（不 continue）

                # ── 低置信度: TextCNN 不确定 → L1.5 再判断 ──
                elif l1_conf <= TEXTCNN_LOW_CONF:
                    if l1_5_chitchat_filter(user_input):
                        if offline or l1_only:
                            print(f"[路由] L1 低置信 ({l1_conf:.2f}) + L1.5 闲聊 → L2 0.8B 离线兜底")
                        else:
                            print(f"[路由] L1 低置信 ({l1_conf:.2f}) + L1.5 闲聊 → L3 云端")
                            cloud_reply = cloud_service.ask(user_input)
                            print(f"\n  [L3 云端回复] {cloud_reply}")
                            continue
                    else:
                        print(f"[路由] L1 置信度 {l1_conf:.2f} → L2 0.8B 推理")

                # ── L1-only 模式: 无 L2 可用 ──
                elif l1_only:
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

                # ── 中等置信度 → L2 推理 ──
                else:
                    if l1_5_chitchat_filter(user_input):
                        if offline or l1_only:
                            print(f"[路由] L1 置信度 {l1_conf:.2f} + L1.5 闲聊 → L2 0.8B 离线兜底")
                        else:
                            print(f"[路由] L1 置信度 {l1_conf:.2f} + L1.5 闲聊 → L3 云端")
                            cloud_reply = cloud_service.ask(user_input)
                            print(f"\n  [L3 云端回复] {cloud_reply}")
                            continue
                    else:
                        print(f"[路由] L1 置信度 {l1_conf:.2f} → L2 0.8B 推理...")

            # ── Layer 2: 0.8B 推理 ──
            layer2_history.append({"role": "user", "content": user_input})
            system_prompt = LAYER2_OFFLINE_PROMPT if offline else LAYER2_SYSTEM_PROMPT
            messages = [{"role": "system", "content": system_prompt}] + layer2_history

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
                    eos_token_id=tokenizer.eos_token_id,
                )

            new_tokens = outputs[0][inputs["input_ids"].shape[1]:]
            raw_output = tokenizer.decode(new_tokens, skip_special_tokens=True).strip()

            if show_raw:
                print(f"[L2 原始输出] {raw_output}")

            # ── 统一解析：用 CommandParser 提取结构化指令 ──
            command = CommandParser.parse(raw_output)

            if command is not None and command.get("command_type") in ("simple", "chain", "timer", "condition", "delay", "cancel"):
                # 新格式：有 command_type，走 L2.5 Scheduler
                print(f"[JSON] {json.dumps(command, ensure_ascii=False, indent=2)}")
                cmd_type = command["command_type"]
                print(f"[路由] L2 0.8B 识别到 [{cmd_type}] 指令 → L2.5 调度引擎")
                result = scheduler.dispatch(command)
                if result["success"]:
                    # 显示执行结果（绿色 OK 前缀）
                    msg = result["message"]
                    print(f"[OK] {msg}")
                else:
                    print(f"[FAIL] {result['message']}")
                layer2_history.append({"role": "assistant", "content": raw_output})
                continue

            # ── 旧格式兼容：只有 event 字段（无 command_type）──
            if command is not None and command.get("event") is not None and command.get("event") != "null":
                print(f"[JSON] {json.dumps(command, ensure_ascii=False, indent=2)}")
                print(f"[路由] L2 0.8B 识别到控制事件 → 执行")
                scheduler.dispatch(command)
                layer2_history.append({"role": "assistant", "content": raw_output})
                continue

            # ── 非结构化输出 → 自然语言回复 ──
            # 判断 L2 是否真正理解了用户意图：
            #   - 输出自然语言（非 JSON）→ L2 已处理（闲聊/问答），直接结束，不上报 L3
            #   - 输出 JSON 但 event=null 且有 action=cloud → L2 明确要求上报
            #   - 输出 JSON 但 event=null 无其他信息 → L2 无法理解，上报 L3
            is_json_output = raw_output.startswith("{") or raw_output.startswith("```")

            if not is_json_output:
                # L2 输出了自然语言 → 已正常处理（闲聊/问答/常识回复）
                print(f"\n  [L2 回复] {raw_output}")
                layer2_history.append({"role": "assistant", "content": raw_output})
                continue

            # L2 输出了 JSON 但 event=null — 可能是拒答或要求上报
            if command and command.get("action") == "cloud":
                # L2 明确要求上报云端
                print(f"[路由] L2 0.8B 主动上报 → L3 云端")
                cloud_reply = cloud_service.ask(user_input)
                print(f"\n  [L3 云端回复] {cloud_reply}")
                layer2_history.append({"role": "assistant", "content": raw_output})
                continue

            # L2 输出了 JSON 但解析失败或 event=null（无法理解）
            if command and (command.get("event") is None or command.get("event") == "null"):
                reply = command.get("reply", "")
                if reply and reply != "null":
                    print(f"\n  [L2 回复] {reply}")
                    layer2_history.append({"role": "assistant", "content": raw_output})
                    continue
                # L2 无法理解 → 离线模式到此结束，在线模式上报 L3
                if offline:
                    print(f"\n  [L2 回复] {raw_output}")
                    layer2_history.append({"role": "assistant", "content": raw_output})
                    continue
                else:
                    print(f"[路由] L2 0.8B 无法理解 → L3 云端")
                    cloud_reply = cloud_service.ask(user_input)
                    print(f"\n  [L3 云端回复] {cloud_reply}")
                    layer2_history.append({"role": "assistant", "content": raw_output})
                    continue

        except Exception as e:
            print(f"[错误] 推理失败: {e}")
            import traceback
            traceback.print_exc()


if __name__ == "__main__":
    main()
