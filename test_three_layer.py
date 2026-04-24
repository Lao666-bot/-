# -*- coding: utf-8 -*-
"""
三层路由自动化测试
==================
验证 L1/L2/L3 路由决策是否正确，覆盖以下场景：
  - L1 直达：高置信度指令 → 直接执行
  - L2 兜底：模糊指令 → 0.8B 推理
  - L3 兜底：开放域 → 云端回复
  - L1 低置信度跳过：直接去 L3

用法：在 llm_micro conda 环境中运行
    python test_three_layer.py
"""

import sys
import os
import json
import time

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE_DIR)

from textcnn_infer import TextCNNInference

# ── 路由阈值（与 interactive.py 一致）──
TEXTCNN_HIGH_CONF = 0.85
TEXTCNN_LOW_CONF = 0.20


def test_l1_direct(textcnn):
    """L1 直达：置信度 >= 0.85 → 直接执行"""
    print("=" * 60)
    print("  测试 1: L1 TextCNN 直达（高置信度指令）")
    print("=" * 60)

    test_cases = [
        "把客厅灯打开",
        "空调调到24度",
        "播放音乐",
        "关掉电视",
        "打开窗帘",
        "启动扫地机器人",
        "晚安",
        "风扇开最大",
    ]

    l1_hits = 0
    for text in test_cases:
        result = textcnn.predict(text)
        event = result["event"]
        conf = result["confidence"]

        if event is not None and conf >= TEXTCNN_HIGH_CONF:
            route = "L1 直接执行 ✓"
            l1_hits += 1
        elif event is not None:
            route = f"L2 0.8B 兜底 (置信度不足)"
        else:
            route = f"L3 云端 (null)"

        print(f"  {text:<20} → {event:<25} conf={conf:.3f}  {route}")

    print(f"\n  结果: {l1_hits}/{len(test_cases)} 命中 L1 直达\n")
    return l1_hits, len(test_cases)


def test_l2_fallback(textcnn):
    """L2 兜底：中低置信度 → 需要 0.8B 推理"""
    print("=" * 60)
    print("  测试 2: L2 0.8B 兜底（模糊/上下文指令）")
    print("=" * 60)

    test_cases = [
        "好冷啊",
        "太热了",
        "有点暗",
        "空气不新鲜",
        "声音太小了",
        "鸡蛋没了补一下",
    ]

    l2_needed = 0
    for text in test_cases:
        result = textcnn.predict(text)
        event = result["event"]
        conf = result["confidence"]

        details = textcnn.predict_with_details(text, top_k=3)
        top3 = ", ".join(f"{d['event']}({d['confidence']:.2f})" for d in details)

        if TEXTCNN_LOW_CONF < conf < TEXTCNN_HIGH_CONF:
            route = "→ L2 0.8B 推理 ✓"
            l2_needed += 1
        elif conf <= TEXTCNN_LOW_CONF:
            route = "→ L3 云端 (跳过 L2)"
        else:
            route = "→ L1 直接执行 (置信度够高)"

        print(f"  {text:<20} → {str(event):<20} conf={conf:.3f}  {route}")
        print(f"    top3: {top3}")

    print(f"\n  结果: {l2_needed}/{len(test_cases)} 正确路由到 L2\n")
    return l2_needed, len(test_cases)


def test_l3_cloud(textcnn):
    """L3 兜底：开放域/无关 → 云端"""
    print("=" * 60)
    print("  测试 3: L3 云端兜底（开放域/无关指令）")
    print("=" * 60)

    test_cases = [
        "今天天气怎么样",
        "讲个笑话",
        "帮我查一下北京到上海的机票",
        "123加456等于多少",
        "你是谁",
        "我想明天去天台山玩，制定计划",
    ]

    l3_needed = 0
    for text in test_cases:
        result = textcnn.predict(text)
        event = result["event"]
        conf = result["confidence"]

        # L3 判定逻辑（与 interactive.py 一致）：
        # 1. event=None 且 conf >= HIGH_CONF → L1 null 直达 L3
        # 2. conf <= LOW_CONF → L3 云端
        # 3. event=None 且 LOW < conf < HIGH → L2 先判断 → null → L3
        if (event is None and conf >= TEXTCNN_HIGH_CONF) or conf <= TEXTCNN_LOW_CONF:
            route = "L1 直达 → L3 云端 ✓"
            l3_needed += 1
        elif event is None:
            route = f"L2 0.8B 先判断 → L3 云端 ✓"
            l3_needed += 1
        else:
            route = f"L2 0.8B 先判断 ({event})"

        print(f"  {text:<28} → {str(event):<20} conf={conf:.3f}  {route}")

    print(f"\n  结果: {l3_needed}/{len(test_cases)} 正确路由到 L3\n")
    return l3_needed, len(test_cases)


def test_layer1_debug(textcnn):
    """测试 :layer1 调试命令的详细输出"""
    print("=" * 60)
    print("  测试 4: :layer1 调试详情（top-5 意图分布）")
    print("=" * 60)

    debug_cases = ["好冷啊", "把灯关了", "今天星期几"]

    for text in debug_cases:
        details = textcnn.predict_with_details(text, top_k=5)
        print(f"\n  输入: {text}")
        for i, d in enumerate(details):
            marker = " ← 选中" if i == 0 else ""
            print(f"    #{i+1}: {d['event']:<25} 置信度: {d['confidence']:.4f}{marker}")
        conf = details[0]["confidence"]
        if conf >= TEXTCNN_HIGH_CONF:
            print(f"  → 路由预测: L1 直接执行")
        elif conf <= TEXTCNN_LOW_CONF:
            print(f"  → 路由预测: L3 云端")
        else:
            print(f"  → 路由预测: L2 0.8B 兜底")

    print()


def main():
    print("\n" + "╔" + "═" * 58 + "╗")
    print("║   三层路由自动化测试                           ║")
    print("║   L1: TextCNN → L2: Qwen-0.8B → L3: 云端大模型  ║")
    print("╚" + "═" * 58 + "╝\n")

    # 加载 TextCNN
    textcnn = TextCNNInference()

    # 运行测试
    l1_ok, l1_total = test_l1_direct(textcnn)
    l2_ok, l2_total = test_l2_fallback(textcnn)
    l3_ok, l3_total = test_l3_cloud(textcnn)
    test_layer1_debug(textcnn)

    # 汇总
    print("=" * 60)
    print("  测试汇总")
    print("=" * 60)
    print(f"  L1 直达:   {l1_ok}/{l1_total}  ({l1_ok/l1_total*100:.0f}%)")
    print(f"  L2 兜底:   {l2_ok}/{l2_total}  (应全部路由到 L2)")
    print(f"  L3 云端:   {l3_ok}/{l3_total}  (应全部路由到 L3)")
    print()

    # 路由覆盖率说明
    total = l1_ok + l2_ok + l3_ok
    print(f"  路由覆盖率: {total}/{l1_total + l2_total + l3_total} "
          f"({total/(l1_total+l2_total+l3_total)*100:.0f}%)")
    print()

    if l1_ok >= l1_total * 0.7:
        print("  [通过] L1 直达率 >= 70%，高置信度指令能快速处理")
    else:
        print("  [注意] L1 直达率偏低，可考虑降低 HIGH_CONF 阈值或补充训练数据")

    if l2_ok >= l2_total * 0.8:
        print("  [通过] L2 兜底率 >= 80%，模糊指令能被正确捕获")
    else:
        print("  [注意] L2 兜底率偏低，部分模糊指令可能被误判为 L1 直达")

    if l3_ok >= l3_total * 0.8:
        print("  [通过] L3 云端率 >= 80%，开放域能被正确识别")
    else:
        print("  [注意] L3 云端率偏低，部分开放域可能被误分类")

    print("\n  测试完成！")


if __name__ == "__main__":
    main()
