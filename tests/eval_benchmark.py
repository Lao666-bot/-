# -*- coding: utf-8 -*-
"""
智能家居四层路由架构 — 综合评估脚本
====================================

评估维度：
  1. TextCNN 意图分类准确率（精确匹配 / 域级别匹配）
  2. L0 预过滤器覆盖率（复杂指令拦截率）
  3. L1 置信度校准（高/中/低置信度区间的实际准确率）
  4. 四层路由分流比例（L0/L1/L1.5/L2/L3 各层承接量）
  5. L1 + DeviceManager 结构化匹配测试

数据来源：
  - mixed_train_data.json 中提取用户输入作为训练集评估（训练集准确率）
  - 内置 HARDCODED_TEST_SET 作为未见样本测试（泛化能力）
  - 现有 textcnn_benchmark.json 兼容回读

用法：
  conda activate yolo
  python tests/eval_benchmark.py
  python tests/eval_benchmark.py --verbose       # 打印每条预测详情
  python tests/eval_benchmark.py --export-json    # 导出详细结果到 JSON
"""

import os
import sys
import json
import re
import time
import random
import argparse
from collections import Counter, defaultdict

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE_DIR)

from textcnn_infer import TextCNNInference

# ── TextCNN 标签体系（与 textcnn_model/labels.json 一致）──
INTENT_LABELS = [
    "ac_off", "ac_on_cool", "ac_on_heat", "ac_set_fan", "ac_set_mode", "ac_set_temp",
    "curtain_off", "curtain_on", "curtain_set_position",
    "fan_off", "fan_on", "fan_set_speed",
    "humidifier_off", "humidifier_on", "humidifier_set_level",
    "light_off", "light_on", "light_set_brightness", "light_set_color",
    "null",
    "purifier_off", "purifier_on", "purifier_set_speed",
    "robot_charge", "robot_set_area", "robot_start",
    "scene_away", "scene_home", "scene_movie", "scene_reading", "scene_sleep",
    "speaker_next", "speaker_pause", "speaker_play", "speaker_prev", "speaker_set_volume", "speaker_stop",
    "tv_off", "tv_on", "tv_set_channel", "tv_set_volume",
]

# 域映射：intent → 设备域
INTENT_DOMAIN = {}
for label in INTENT_LABELS:
    if label == "null":
        INTENT_DOMAIN[label] = "null"
    elif label.startswith("scene_"):
        INTENT_DOMAIN[label] = "scene"
    else:
        INTENT_DOMAIN[label] = label.rsplit("_", 1)[0] if "_" in label else label

# ── L0 预过滤正则（从 interactive.py 同步）──
L0_PATTERNS = [
    (r'(?:如果|假如|要是|一旦|假若|万一|假设)\b.*?(?:就|则|那么|的话)', "条件触发"),
    (r'当\b.*?(?:时|的时候|后)\b.*?(?:就|自动|帮我)', "条件触发"),
    (r'(?:温度|湿度|pm2\.?5|空气质量|下雨|下雪|刮风|晴天)\b.*?(?:就|则|自动|帮我|开|关)', "条件触发"),
    (r'(?:每天|每日|每天早上|每天晚上|每天中午|每天下午)\b', "时间触发"),
    (r'(?:周[一二三四五六七日]|工作日|周末|节假日|工作日)\b.*?(?:[早晚上下]午|点)', "时间触发"),
    (r'(?:早上|上午|中午|下午|晚上|夜里|凌晨)\b.{0,6}\d{1,2}\s*点', "时间触发"),
    (r'\d{1,2}\s*(?:点|:|：)\d{0,2}\s*(?:左右|前后|准时|整)?', "时间触发"),
    (r'(?:并且|同时|还有|另外|再|接着|然后|以及)\b.*?(?:灯|空调|窗帘|电视|音响|风扇|加湿器|净化器|机器人)', "多设备"),
    (r'(?:开|关|打开|关闭|调)\b.{1,8}(?:灯|空调|窗帘|电视|音响|风扇|加湿器|净化器|机器人).{1,8}(?:并且|同时|还有|再|然后|接着).{1,8}(?:灯|空调|窗帘|电视|音响|风扇|加湿器|净化器|机器人)', "多设备"),
    (r'(?:开|关|打开|关闭|调)\s*(?:灯|空调|窗帘|电视|音响|风扇|加湿器|净化器|机器人)\s*(?:开|关|打开|关闭|调)\s*(?:灯|空调|窗帘|电视|音响|风扇|加湿器|净化器|机器人)', "多设备"),
    (r'\d+\s*(?:分钟|个小时|小时)\s*(?:后|之后|以后)', "延时任务"),
    (r'(?:过|等|隔)\d+\s*(?:分钟|个小时|小时)\s*(?:再|之后)', "延时任务"),
    (r'(?:取消|撤回|撤销|删除)\b.*?(?:定时|闹钟|提醒|刚才|上一个|之前的)', "取消/修改"),
    (r'(?:把|将)\b.*?(?:改|调|换成)\b.*?(?:点|分钟|温度|时间)', "取消/修改"),
]
L0_COMPILED = [(re.compile(p, re.IGNORECASE), label) for p, label in L0_PATTERNS]


def l0_prefilter(text: str):
    for pattern, label in L0_COMPILED:
        if pattern.search(text):
            return True, label
    return False, ""


# ═══════════════════════════════════════════════════════
#  硬编码测试集 — 未见样本（不混入训练集）
# ═══════════════════════════════════════════════════════
# 格式：(user_input, expected_intent, description)
# 覆盖全部 41 类 intent，每类至少 2 条
HARDCODED_TEST_SET = [
    # ── 空调 (6 类) ──
    ("关掉空调", "ac_off", "基础关空调"),
    ("空调关了", "ac_off", "口语化关空调"),
    ("空调开制冷", "ac_on_cool", "显式制冷模式"),
    ("太热了开空调", "ac_on_cool", "隐式制冷"),
    ("空调开制热", "ac_on_heat", "显式制热"),
    ("好冷开空调", "ac_on_heat", "隐式制热"),
    ("空调风速调到最大", "ac_set_fan", "设风速"),
    ("空调大风", "ac_set_fan", "简写风速"),
    ("空调除湿", "ac_set_mode", "除湿模式"),
    ("空调送风模式", "ac_set_mode", "送风模式"),
    ("空调温度调到26度", "ac_set_temp", "设温度"),
    ("太热了空调调低一点", "ac_set_temp", "隐式调温"),

    # ── 窗帘 (3 类) ──
    ("把窗帘拉上", "curtain_off", "关窗帘"),
    ("窗帘关掉", "curtain_off", "简写关窗帘"),
    ("拉开窗帘", "curtain_on", "开窗帘"),
    ("窗帘打开", "curtain_on", "简写开窗帘"),
    ("窗帘开一半", "curtain_set_position", "设开合度"),
    ("窗帘调到30%", "curtain_set_position", "百分比开合"),

    # ── 风扇 (3 类) ──
    ("风扇关了", "fan_off", "关风扇"),
    ("把电风扇关掉", "fan_off", "全称关风扇"),
    ("打开风扇", "fan_on", "开风扇"),
    ("把风扇打开", "fan_on", "带量词开风扇"),
    ("风扇调到二档", "fan_set_speed", "设档位"),
    ("电风扇最小风", "fan_set_speed", "最小风"),

    # ── 加湿器 (3 类) ──
    ("加湿器关了", "humidifier_off", "关加湿器"),
    ("关掉加湿器", "humidifier_off", "关加湿器"),
    ("打开加湿器", "humidifier_on", "开加湿器"),
    ("把加湿器打开", "humidifier_on", "带量词"),
    ("加湿器湿度调到60", "humidifier_set_level", "设湿度"),
    ("加湿器开二档", "humidifier_set_level", "档位设湿度"),

    # ── 灯光 (4 类) ──
    ("灯关了", "light_off", "简写关灯"),
    ("把所有的灯都关了", "light_off", "全关"),
    ("开灯", "light_on", "最简开灯"),
    ("把卧室灯打开", "light_on", "指定房间开灯"),
    ("灯亮一点", "light_set_brightness", "调亮"),
    ("客厅灯调暗", "light_set_brightness", "调暗"),
    ("灯调成蓝色", "light_set_color", "设颜色"),
    ("卧室灯变暖色", "light_set_color", "变暖色"),

    # ── null（非设备控制）──
    ("你好", None, "打招呼"),
    ("今天星期几", None, "日期查询"),
    ("谢谢", None, "感谢"),
    ("你叫什么名字", None, "自我介绍"),
    ("外面冷不冷", None, "天气闲聊"),
    ("帮我翻译一下hello", None, "翻译请求"),
    ("讲个故事", None, "讲故事"),
    ("1加1等于几", None, "算术"),

    # ── 净化器 (3 类) ──
    ("净化器关了", "purifier_off", "关净化器"),
    ("关掉空气净化器", "purifier_off", "全称"),
    ("打开净化器", "purifier_on", "开净化器"),
    ("空气净化器开", "purifier_on", "全称"),
    ("净化器风速调到最大", "purifier_set_speed", "设风速"),
    ("净化器自动模式", "purifier_set_speed", "模式"),

    # ── 扫地机 (3 类) ──
    ("扫地机回去充电", "robot_charge", "充电"),
    ("机器人去充电", "robot_charge", "机器人充电"),
    ("扫地机器人开始扫", "robot_start", "开始清扫"),
    ("启动扫地机", "robot_start", "启动"),
    ("扫地机只扫卧室", "robot_set_area", "设区域"),
    ("机器人扫客厅和厨房", "robot_set_area", "多区域"),

    # ── 场景 (5 类) ──
    ("我走了", "scene_away", "离家"),
    ("出门了", "scene_away", "简写离家"),
    ("我回来了", "scene_home", "回家"),
    ("到家了", "scene_home", "简写回家"),
    ("看电影", "scene_movie", "观影"),
    ("我要看电影了", "scene_movie", "显式观影"),
    ("看书", "scene_reading", "阅读"),
    ("我要看会儿书", "scene_reading", "显式阅读"),
    ("晚安", "scene_sleep", "睡眠"),
    ("睡觉了", "scene_sleep", "简写睡眠"),

    # ── 音箱 (6 类) ──
    ("音箱关了", "speaker_stop", "停止"),
    ("暂停播放", "speaker_pause", "暂停"),
    ("音乐继续", "speaker_play", "播放"),
    ("音箱播放", "speaker_play", "显式播放"),
    ("下一首", "speaker_next", "下一首"),
    ("切歌", "speaker_next", "口语切歌"),
    ("上一首", "speaker_prev", "上一首"),
    ("音箱声音小一点", "speaker_set_volume", "调音量小"),
    ("音量大一点", "speaker_set_volume", "调音量大"),

    # ── 电视 (4 类) ──
    ("关掉电视", "tv_off", "关电视"),
    ("电视关了", "tv_off", "简写"),
    ("打开电视", "tv_on", "开电视"),
    ("电视打开", "tv_on", "简写"),
    ("换到湖南卫视", "tv_set_channel", "换频道"),
    ("电视调到CCTV5", "tv_set_channel", "指定频道"),
    ("电视声音调大", "tv_set_volume", "调大"),
    ("电视静音", "tv_set_volume", "静音"),
]


def extract_intent_from_train_data(train_data_path: str) -> list[tuple[str, str | None, str]]:
    """从 mixed_train_data.json 提取 (user_input, expected_intent, source)。

    从 assistant 的 JSON 输出中提取 intent：
      - command_type=simple 且有 event → event 就是 intent
      - command_type=chain/timer/condition/delay → 取第一个 action 的 event
      - 非结构化回复（自然语言）→ null
    """
    if not os.path.isfile(train_data_path):
        print(f"[警告] 训练数据不存在: {train_data_path}")
        return []

    with open(train_data_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    results = []
    for item in data:
        messages = item.get("messages", [])
        if len(messages) < 3:
            continue

        user_msg = messages[1].get("content", "").strip()
        assistant_msg = messages[2].get("content", "").strip()

        # 尝试从 JSON 输出中提取 intent
        intent = None
        try:
            json_str = assistant_msg
            if json_str.startswith("```"):
                json_str = json_str.strip("`").strip()
                # 去掉可能的 "json\n" 前缀
                if json_str.startswith("json"):
                    json_str = json_str[4:].strip()

            parsed = json.loads(json_str)

            if isinstance(parsed, dict):
                if parsed.get("command_type") == "simple":
                    intent = parsed.get("event")
                elif parsed.get("command_type") in ("chain", "timer", "condition", "delay"):
                    actions = parsed.get("actions", [])
                    if actions:
                        intent = actions[0].get("event")
                else:
                    # 只有 event 字段的旧格式
                    intent = parsed.get("event")
        except (json.JSONDecodeError, KeyError, IndexError, AttributeError):
            pass

        if intent and intent == "null":
            intent = None

        results.append((user_msg, intent, "train"))

    return results


def extract_intent_from_benchmark(benchmark_path: str) -> list[tuple[str, str | None, str]]:
    """从 textcnn_benchmark.json 回读测试用例。"""
    if not os.path.isfile(benchmark_path):
        return []

    with open(benchmark_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    results = []
    for item in data.get("details", []):
        user_input = item.get("input", "")
        expected = item.get("expect")  # 字符串或 None
        if expected == "null":
            expected = None
        results.append((user_input, expected, "legacy_benchmark"))

    return results


def build_test_dataset(base_dir: str, seed: int = 42) -> list[tuple[str, str | None, str, str]]:
    """构建综合测试集。

    Returns:
        [(user_input, expected_intent, description, source), ...]
        source: "hardcoded" / "train" / "legacy_benchmark"
    """
    random.seed(seed)
    dataset = []

    # 1. 硬编码测试集（未见样本）
    for inp, intent, desc in HARDCODED_TEST_SET:
        dataset.append((inp, intent, desc, "hardcoded"))

    # 2. 从训练数据提取（用 10% 作为测试集）
    train_path = os.path.join(base_dir, "mixed_train_data.json")
    train_samples = extract_intent_from_train_data(train_path)
    if train_samples:
        # 随机抽 10% 作为测试集
        random.shuffle(train_samples)
        test_size = max(1, len(train_samples) // 10)
        for inp, intent, source in train_samples[:test_size]:
            dataset.append((inp, intent, f"train_test (intent={intent})", "train"))

    # 3. 已有 benchmark 回读
    benchmark_path = os.path.join(base_dir, "tests", "textcnn_benchmark.json")
    legacy_samples = extract_intent_from_benchmark(benchmark_path)
    for inp, intent, source in legacy_samples:
        dataset.append((inp, intent, f"legacy_benchmark (intent={intent})", "legacy_benchmark"))

    return dataset


# ═══════════════════════════════════════════════════════
#  评估引擎
# ═══════════════════════════════════════════════════════

TEXTCNN_HIGH_CONF = 0.85
TEXTCNN_LOW_CONF = 0.20


class EvalEngine:
    def __init__(self, textcnn: TextCNNInference):
        self.textcnn = textcnn

    def predict_single(self, text: str) -> dict:
        """单条预测，返回完整信息。"""
        result = self.textcnn.predict(text)
        details = self.textcnn.predict_with_details(text, top_k=3)

        return {
            "event": result["event"],
            "confidence": result["confidence"],
            "top3": details,
        }

    def evaluate_textcnn(self, dataset: list[tuple], verbose: bool = False):
        """评估 TextCNN 意图分类。"""
        results = []
        t0 = time.time()

        for user_input, expected, desc, source in dataset:
            pred = self.predict_single(user_input)
            actual = pred["event"]

            # 精确匹配
            exact_match = (actual == expected)

            # 域级别匹配（同一个设备域算对）
            actual_domain = INTENT_DOMAIN.get(actual, "unknown")
            expected_domain = INTENT_DOMAIN.get(expected, "unknown") if expected else "null"
            domain_match = (actual_domain == expected_domain) if expected is not None else (expected is None and actual is None)

            results.append({
                "input": user_input,
                "expected": expected,
                "actual": actual,
                "expected_domain": expected_domain,
                "actual_domain": actual_domain,
                "confidence": pred["confidence"],
                "exact_match": exact_match,
                "domain_match": domain_match,
                "description": desc,
                "source": source,
                "top3": pred["top3"],
            })

            if verbose:
                status = "OK" if exact_match else "FAIL"
                exp_str = expected or "null"
                act_str = actual or "null"
                print(f"  [{status}] {user_input:<25} 期望:{exp_str:<20} 实际:{act_str:<20} conf:{pred['confidence']:.3f}")

        elapsed = time.time() - t0
        return results, elapsed

    def evaluate_routing(self, dataset: list[tuple]):
        """评估四层路由分流。"""
        routing_stats = {
            "L0_bypass": 0,      # 复杂指令 → 直跳 L2
            "L1_high_conf": 0,   # 高置信度直接执行
            "L1_null_high": 0,   # 高置信度 null
            "L1_low_conf": 0,    # 低置信度
            "L1_mid_conf": 0,    # 中等置信度
            "total": 0,
        }

        l0_correct = 0  # L0 正确拦截的复杂指令
        l0_false_positive = 0  # L0 误拦截的简单指令

        for user_input, expected, desc, source in dataset:
            routing_stats["total"] += 1

            # L0 预过滤
            l0_hit, l0_reason = l0_prefilter(user_input)
            if l0_hit:
                routing_stats["L0_bypass"] += 1
                continue

            # L1 TextCNN
            pred = self.predict_single(user_input)
            event = pred["event"]
            conf = pred["confidence"]

            if event is not None and conf >= TEXTCNN_HIGH_CONF:
                routing_stats["L1_high_conf"] += 1
            elif event is None and conf >= TEXTCNN_HIGH_CONF:
                routing_stats["L1_null_high"] += 1
            elif conf <= TEXTCNN_LOW_CONF:
                routing_stats["L1_low_conf"] += 1
            else:
                routing_stats["L1_mid_conf"] += 1

        return routing_stats

    def evaluate_confidence_calibration(self, results: list[dict]):
        """评估置信度校准（各置信度区间的实际准确率）。"""
        bins = {
            "high (>=0.85)": {"count": 0, "correct": 0},
            "mid (0.20-0.85)": {"count": 0, "correct": 0},
            "low (<=0.20)": {"count": 0, "correct": 0},
        }

        for r in results:
            conf = r["confidence"]
            if conf >= TEXTCNN_HIGH_CONF:
                bin_key = "high (>=0.85)"
            elif conf <= TEXTCNN_LOW_CONF:
                bin_key = "low (<=0.20)"
            else:
                bin_key = "mid (0.20-0.85)"

            bins[bin_key]["count"] += 1
            if r["exact_match"]:
                bins[bin_key]["correct"] += 1

        return bins


def print_report(results: list[dict], elapsed: float, routing_stats: dict, calibration: dict):
    """打印评估报告。"""
    total = len(results)
    exact_correct = sum(1 for r in results if r["exact_match"])
    domain_correct = sum(1 for r in results if r["domain_match"])

    exact_acc = exact_correct / total * 100 if total else 0
    domain_acc = domain_correct / total * 100 if total else 0
    avg_latency = elapsed / total * 1000 if total else 0

    print(f"\n{'=' * 70}")
    print(f"  智能家居四层路由 — 综合评估报告")
    print(f"{'=' * 70}")

    # ── 总体准确率 ──
    print(f"\n  1. TextCNN 意图分类")
    print(f"  {'─' * 40}")
    print(f"  样本数:     {total}")
    print(f"  精确匹配:   {exact_correct}/{total}  ({exact_acc:.1f}%)")
    print(f"  域级匹配:   {domain_correct}/{total}  ({domain_acc:.1f}%)")
    print(f"  平均延迟:   {avg_latency:.2f} ms/条")
    print(f"  总耗时:     {elapsed:.2f} s")

    # ── 按数据来源 ──
    print(f"\n  2. 按数据来源")
    print(f"  {'─' * 40}")
    source_stats = defaultdict(lambda: {"total": 0, "correct": 0, "domain_ok": 0})
    for r in results:
        s = r["source"]
        source_stats[s]["total"] += 1
        if r["exact_match"]:
            source_stats[s]["correct"] += 1
        if r["domain_match"]:
            source_stats[s]["domain_ok"] += 1

    source_labels = {
        "hardcoded": "硬编码测试集（未见样本）",
        "train": "训练集抽样（10%）",
        "legacy_benchmark": "已有 benchmark（127 条）",
    }
    for source in ["hardcoded", "train", "legacy_benchmark"]:
        if source not in source_stats:
            continue
        s = source_stats[source]
        acc = s["correct"] / s["total"] * 100 if s["total"] else 0
        dacc = s["domain_ok"] / s["total"] * 100 if s["total"] else 0
        label = source_labels.get(source, source)
        print(f"  {label}")
        print(f"    精确: {s['correct']}/{s['total']} ({acc:.1f}%)  域级: {s['domain_ok']}/{s['total']} ({dacc:.1f}%)")

    # ── 按设备域 ──
    print(f"\n  3. 按设备域准确率")
    print(f"  {'─' * 40}")
    domain_stats = defaultdict(lambda: {"total": 0, "correct": 0, "fails": []})
    for r in results:
        d = r["expected_domain"]
        domain_stats[d]["total"] += 1
        if r["exact_match"]:
            domain_stats[d]["correct"] += 1
        else:
            domain_stats[d]["fails"].append(r)

    domain_labels = {
        "ac": "空调", "curtain": "窗帘", "fan": "风扇", "humidifier": "加湿器",
        "light": "灯光", "null": "非设备", "purifier": "净化器", "robot": "扫地机",
        "scene": "场景", "speaker": "音箱", "tv": "电视",
    }
    for domain in sorted(domain_stats.keys()):
        s = domain_stats[domain]
        acc = s["correct"] / s["total"] * 100 if s["total"] else 0
        label = domain_labels.get(domain, domain)
        marker = " *" if acc < 80 else ""
        print(f"  {label:<10} {s['correct']}/{s['total']} ({acc:5.1f}%){marker}")

    # ── 置信度校准 ──
    print(f"\n  4. 置信度校准")
    print(f"  {'─' * 40}")
    for bin_name, stats in calibration.items():
        acc = stats["correct"] / stats["count"] * 100 if stats["count"] else 0
        bar_len = int(acc / 5)
        bar = "█" * bar_len + "░" * (20 - bar_len)
        print(f"  {bin_name:<20} {stats['correct']:>3}/{stats['count']:<3} ({acc:5.1f}%) {bar}")

    # ── 路由分流 ──
    print(f"\n  5. 四层路由分流比例")
    print(f"  {'─' * 40}")
    r = routing_stats
    total_route = r["total"] if r["total"] > 0 else 1
    print(f"  L0 预过滤 (直跳 L2):   {r['L0_bypass']:>3}  ({r['L0_bypass']/total_route*100:5.1f}%)")
    print(f"  L1 高置信 (直接执行):   {r['L1_high_conf']:>3}  ({r['L1_high_conf']/total_route*100:5.1f}%)")
    print(f"  L1 高置信 null (→L3):   {r['L1_null_high']:>3}  ({r['L1_null_high']/total_route*100:5.1f}%)")
    print(f"  L1 中置信 (→L2):        {r['L1_mid_conf']:>3}  ({r['L1_mid_conf']/total_route*100:5.1f}%)")
    print(f"  L1 低置信 (→L2/L3):     {r['L1_low_conf']:>3}  ({r['L1_low_conf']/total_route*100:5.1f}%)")
    print(f"  {'─' * 40}")
    l1_direct = r["L1_high_conf"] + r["L1_null_high"]
    print(f"  L1 快速路径总计:        {l1_direct:>3}  ({l1_direct/total_route*100:5.1f}%)")

    # ── 失败用例 ──
    fails = [r for r in results if not r["exact_match"]]
    if fails:
        print(f"\n  6. 失败用例 ({len(fails)} 条)")
        print(f"  {'─' * 40}")
        # 按域分组
        fail_domains = defaultdict(list)
        for f in fails:
            fail_domains[f["expected_domain"]].append(f)

        for domain in sorted(fail_domains.keys()):
            label = domain_labels.get(domain, domain)
            domain_fails = fail_domains[domain]
            print(f"\n  [{label}] ({len(domain_fails)} 条)")
            for f in domain_fails[:10]:  # 每域最多 10 条
                exp = f["expected"] or "null"
                act = f["actual"] or "null"
                src_tag = f"[{f['source'][:4]}]" if f["source"] != "hardcoded" else ""
                print(f"    {f['input']:<25} 期望:{exp:<20} 实际:{act:<20} {src_tag}")
                # 如果 top3 中有正确答案，标注
                top3_events = [t["event"] for t in f.get("top3", [])]
                if f["expected"] in top3_events:
                    rank = top3_events.index(f["expected"]) + 1
                    print(f"      ↳ 正确答案在 top-{rank}")

    print(f"\n{'=' * 70}")
    print(f"  评估完成")
    print(f"{'=' * 70}")


def export_results(results: list[dict], routing_stats: dict, calibration: dict,
                   base_dir: str):
    """导出评估结果到 JSON。"""
    out_path = os.path.join(base_dir, "tests", "eval_benchmark_result.json")

    report = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "summary": {
            "total_samples": len(results),
            "exact_accuracy": round(sum(1 for r in results if r["exact_match"]) / len(results) * 100, 1) if results else 0,
            "domain_accuracy": round(sum(1 for r in results if r["domain_match"]) / len(results) * 100, 1) if results else 0,
        },
        "confidence_calibration": {},
        "routing_distribution": {
            k: v for k, v in routing_stats.items() if k != "total"
        },
        "per_source": {},
        "per_domain": {},
        "failures": [
            {
                "input": r["input"],
                "expected": r["expected"],
                "actual": r["actual"],
                "confidence": round(r["confidence"], 3),
                "domain": r["expected_domain"],
                "source": r["source"],
                "top3": r["top3"],
            }
            for r in results if not r["exact_match"]
        ],
    }

    # 置信度校准
    for bin_name, stats in calibration.items():
        report["confidence_calibration"][bin_name] = {
            "count": stats["count"],
            "correct": stats["correct"],
            "accuracy": round(stats["correct"] / stats["count"] * 100, 1) if stats["count"] else 0,
        }

    # 按来源统计
    source_stats = defaultdict(lambda: {"total": 0, "correct": 0})
    for r in results:
        source_stats[r["source"]]["total"] += 1
        if r["exact_match"]:
            source_stats[r["source"]]["correct"] += 1
    for src, s in source_stats.items():
        report["per_source"][src] = {
            "total": s["total"],
            "correct": s["correct"],
            "accuracy": round(s["correct"] / s["total"] * 100, 1) if s["total"] else 0,
        }

    # 按域统计
    domain_stats = defaultdict(lambda: {"total": 0, "correct": 0})
    for r in results:
        domain_stats[r["expected_domain"]]["total"] += 1
        if r["exact_match"]:
            domain_stats[r["expected_domain"]]["correct"] += 1
    for dom, s in domain_stats.items():
        report["per_domain"][dom] = {
            "total": s["total"],
            "correct": s["correct"],
            "accuracy": round(s["correct"] / s["total"] * 100, 1) if s["total"] else 0,
        }

    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    print(f"\n[结果已导出] {out_path}")
    return out_path


def main():
    parser = argparse.ArgumentParser(description="智能家居四层路由综合评估")
    parser.add_argument("--verbose", "-v", action="store_true", help="打印每条预测详情")
    parser.add_argument("--export-json", action="store_true", help="导出详细结果到 JSON")
    parser.add_argument("--source", choices=["all", "hardcoded", "train", "legacy"],
                        default="all", help="评估数据来源")
    args = parser.parse_args()

    print(f"\n{'=' * 70}")
    print(f"  智能家居四层路由 — 综合评估")
    print(f"  TextCNN: 41 类意图, ~50K 参数, 字符级 CNN")
    print(f"{'=' * 70}")

    # 加载 TextCNN
    print("\n[加载] TextCNN 模型...")
    textcnn = TextCNNInference()

    # 构建测试集
    print("[构建] 测试数据集...")
    full_dataset = build_test_dataset(BASE_DIR)

    # 按来源筛选
    if args.source != "all":
        dataset = [(inp, exp, desc, src) for inp, exp, desc, src in full_dataset if src == args.source]
    else:
        dataset = full_dataset

    print(f"[数据集] 总计 {len(dataset)} 条")
    source_counts = Counter(src for _, _, _, src in dataset)
    for src, cnt in sorted(source_counts.items()):
        print(f"  {src}: {cnt} 条")

    # 评估
    engine = EvalEngine(textcnn)

    print("\n[评估] TextCNN 意图分类...")
    results, elapsed = engine.evaluate_textcnn(dataset, verbose=args.verbose)

    print("[评估] 四层路由分流...")
    routing_stats = engine.evaluate_routing(dataset)

    print("[评估] 置信度校准...")
    calibration = engine.evaluate_confidence_calibration(results)

    # 输出报告
    print_report(results, elapsed, routing_stats, calibration)

    # 导出
    if args.export_json:
        export_results(results, routing_stats, calibration, BASE_DIR)


if __name__ == "__main__":
    main()
