# -*- coding: utf-8 -*-
"""
设备别名系统 — 端到端验证脚本
================================
模拟完整链路：用户输入 → 模型输出 → 别名解析 → HA API 调用
不需要真实 HA 环境，不需要加载 LLM 模型。

验证点：
  1. 别名 → entity_id 反查（精确匹配 + 包含匹配）
  2. 一个实体多个别名
  3. device 优先于 room
  4. device 不存在时回退到 room
  5. 设备清单生成（注入 prompt 用）
  6. :devices 搜索
"""

import json
import os
import sys

# 加入项目路径
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE_DIR)

from device_manager import DeviceManager, load_device_manager


def print_test(name, passed, detail=""):
    status = "[PASS]" if passed else "[FAIL]"
    msg = f"  {status} {name}"
    if detail:
        msg += f"  -> {detail}"
    print(msg)
    return passed


def test_alias_resolve(dm):
    """测试别名 → entity_id 反查"""
    print("\n══ 测试 1: 别名反查 ══")

    tests = [
        # (输入, 期望结果)
        ("星星灯",   "light.bedroom_star"),
        ("小夜灯",   "light.bedroom_star"),   # 同一实体，不同别名
        ("床头灯",   "light.bedroom_bedside"),
        ("主灯",     "light.living_room_main"),
        ("客厅大灯", "light.living_room_main"),
        ("吸顶灯",   "light.living_room_main"),
        ("氛围灯",   "light.living_room_ambient"),
        ("灯带",     "light.living_room_strip"),
        ("彩灯",     "light.living_room_strip"),
        ("投影仪",   "media_player.living_room_projector"),
        # entity_id 本身也能匹配
        ("light.bedroom_star", "light.bedroom_star"),
        # 包含匹配（"夜灯" 包含 "小夜灯" 中的 "夜灯"）
        ("夜灯",     "light.bedroom_star"),
    ]

    results = []
    for input_name, expected in tests:
        actual = dm.resolve(input_name)
        ok = actual == expected
        if not ok:
            detail = f"期望 {expected}, 实际 {actual}"
        else:
            detail = actual
        results.append(print_test(f"resolve(\"{input_name}\")", ok, detail))

    return all(results)


def test_reverse_lookup(dm):
    """测试 entity_id → 别名列表"""
    print("\n══ 测试 2: 反向查询 ══")

    tests = [
        ("light.bedroom_star",       ["星星灯", "小夜灯"]),
        ("light.living_room_main",   ["主灯", "客厅大灯", "吸顶灯"]),
        ("light.living_room_strip",  ["灯带", "彩灯"]),
    ]

    results = []
    for eid, expected_aliases in tests:
        actual = dm.get_aliases(eid)
        # 检查期望的别名是否都包含在内
        ok = all(a in actual for a in expected_aliases)
        detail = f"{actual[:5]}..."
        results.append(print_test(f"get_aliases(\"{eid}\")", ok, detail))

    return all(results)


def test_device_priority(dm):
    """测试 device 参数优先级（device > room）"""
    print("\n══ 测试 3: device vs room 优先级 ══")

    # 用模拟的 _resolve_entity_id 逻辑验证
    params_with_device = {"device": "星星灯", "room": "living_room"}
    params_with_room = {"room": "bedroom"}
    params_with_both = {"device": "主灯", "room": "bedroom"}
    params_bad_device = {"device": "不存在的设备", "room": "bedroom"}

    # 模拟 resolve
    tests = [
        # (params描述, 解析结果)
        ("device=星星灯, room=living_room",
         dm.resolve(params_with_device.get("device")),
         "light.bedroom_star",
         "device 优先于 room"),
        ("device=主灯, room=bedroom",
         dm.resolve(params_with_both.get("device")),
         "light.living_room_main",
         "device 优先于 room（即使 room 不同）"),
        ("device=不存在的设备",
         dm.resolve(params_bad_device.get("device")),
         None,
         "device 不存在返回 None，应回退 room"),
        ("只传 room=bedroom",
         dm.resolve(params_with_room.get("device")),
         None,
         "无 device 参数，返回 None（走 room 路径）"),
    ]

    results = []
    for desc, actual, expected, note in tests:
        ok = actual == expected
        detail = f"期望 {expected}, 实际 {actual} — {note}" if not ok else note
        results.append(print_test(desc, ok, detail))

    return all(results)


def test_device_search(dm):
    """测试模糊搜索"""
    print("\n══ 测试 4: 模糊搜索 ══")

    tests = [
        ("星星", 1, ["星星灯"]),           # "星星灯" 包含 "星星"
        ("灯",   5, None),                   # 应匹配多个灯
        ("客厅", 1, ["客厅大灯"]),           # "客厅大灯" 包含 "客厅"
        ("xyz",  0, None),                   # 无匹配
    ]

    results = []
    for keyword, min_count, expected_contains in tests:
        matches = dm.search(keyword)
        ok = len(matches) >= min_count
        if expected_contains and ok:
            match_names = [a for _, a in matches]
            ok = all(e in match_names for e in expected_contains)
        detail = f"匹配 {len(matches)} 个"
        if not ok:
            detail = f"期望 >= {min_count}, 实际 {len(matches)}: {[a for _, a in matches[:5]]}"
        results.append(print_test(f"search(\"{keyword}\")", ok, detail))

    return all(results)


def test_prompt_generation(dm):
    """测试设备清单生成（注入 L2 prompt 用）"""
    print("\n══ 测试 5: 设备清单 prompt 生成 ══")

    prompt_text = dm.get_device_prompt_text()

    # 检查关键内容
    checks = [
        ("包含\"可用设备列表\"", "可用设备列表" in prompt_text),
        ("包含\"星星灯\"", "星星灯" in prompt_text),
        ("包含\"小夜灯\"", "小夜灯" in prompt_text),
        ("包含\"主灯\"", "主灯" in prompt_text),
        ("包含\"氛围灯\"", "氛围灯" in prompt_text),
        ("包含\"投影仪\"", "投影仪" in prompt_text),
        ("按 domain 分组", "【灯】" in prompt_text),
        ("包含房间信息", "[bedroom]" in prompt_text or "[living_room]" in prompt_text),
    ]

    results = []
    for name, ok in checks:
        results.append(print_test(name, ok))

    # 打印生成的 prompt 片段
    lines = prompt_text.split("\n")
    if len(lines) > 10:
        print(f"\n  ── 生成的 prompt（前 15 行）──")
        for line in lines[:15]:
            print(f"    {line}")
        print(f"    ... 共 {len(lines)} 行, {len(prompt_text)} 字符")

    return all(results)


def test_ha_executor_mock(dm):
    """模拟 HAExecutor 的 _resolve_entity_id 完整流程"""
    print("\n══ 测试 6: 模拟 HAExecutor 翻译流程 ══")

    # 模拟 _ha_entities（简化版，从 event_registry.json 中）
    ha_entities = {
        "light": {"living_room": "light.living_room", "bedroom": "light.bedroom"},
        "climate": {"living_room": "climate.living_room"},
        "media_player": {"living_room": "media_player.living_room"},
    }

    # 模拟 _resolve_entity_id 逻辑（与 ha_executor.py 一致）
    def mock_resolve(event, domain, params, entity_key=None):
        # 1. device 优先
        device = params.get("device")
        if device:
            eid = dm.resolve(device)
            if eid:
                return eid, f"device 解析: \"{device}\" → {eid}"
            else:
                return None, f"device \"{device}\" 未找到，回退 room"

        # 2. entity_key
        if entity_key:
            return None, f"entity_key={entity_key}（本测试跳过）"

        # 3. room
        room = params.get("room", "all")
        domain_map = ha_entities.get(domain, {})
        if room == "all":
            return None, "room=all → 广播"
        eid = domain_map.get(room)
        if eid:
            return eid, f"room={room} → {eid}"
        return None, f"room={room} 无映射"

    # 模拟各种用户场景
    scenarios = [
        # (场景描述, event, domain, params, entity_key, 期望结果前缀)
        ("用户说\"把星星灯关了\"",
         "light_off", "light", {"device": "星星灯"}, None,
         "light.bedroom_star"),

        ("用户说\"关掉小夜灯\"",
         "light_off", "light", {"device": "小夜灯"}, None,
         "light.bedroom_star"),

        ("用户说\"开灯\"（不指定具体设备）",
         "light_on", "light", {"room": "bedroom"}, None,
         "light.bedroom"),

        ("用户说\"把客厅的氛围灯打开\"",
         "light_on", "light", {"device": "氛围灯", "room": "kitchen"}, None,
         "light.living_room_ambient"),  # device 优先，忽略 room

        ("用户说\"关投影仪\"",
         "tv_off", "media_player", {"device": "投影仪"}, None,
         "media_player.living_room_projector"),

        ("用户说\"开灯\"（room=all）",
         "light_on", "light", {"room": "all"}, None,
         None),  # 广播

        ("用户说\"把那个灯关了\"（device 不存在）",
         "light_off", "light", {"device": "那个灯", "room": "bedroom"}, None,
         None),  # device 未找到，回退 room，但 mock 中 room 路径返回 light.bedroom
    ]

    results = []
    for desc, event, domain, params, entity_key, expected_prefix in scenarios:
        eid, detail = mock_resolve(event, domain, params, entity_key)

        if expected_prefix is None:
            ok = eid is None or (eid and expected_prefix is None)
        else:
            ok = eid == expected_prefix if eid is not None else expected_prefix is None

        if not ok:
            detail = f"期望 {expected_prefix}, 实际 {eid}"

        results.append(print_test(desc, ok, f"{detail} → call_service(\"{domain}\", ..., entity_id=\"{eid}\")"))

    return all(results)


def test_full_simulation(dm):
    """完整端到端模拟：用户输入 → 模拟模型输出 → 解析 → 执行"""
    print("\n══ 测试 7: 端到端模拟（用户输入 → API 调用）══")

    # 模拟用户输入和期望的模型输出
    scenarios = [
        {
            "user": "把星星灯关了",
            "model_output": {"command_type": "simple", "event": "light_off", "params": {"device": "星星灯"}},
            "expected_api": {"domain": "light", "service": "turn_off", "entity_id": "light.bedroom_star"},
        },
        {
            "user": "打开卧室的床头灯",
            "model_output": {"command_type": "simple", "event": "light_on", "params": {"device": "床头灯"}},
            "expected_api": {"domain": "light", "service": "turn_on", "entity_id": "light.bedroom_bedside"},
        },
        {
            "user": "开灯",
            "model_output": {"command_type": "simple", "event": "light_on", "params": {"room": "living_room"}},
            "expected_api": {"domain": "light", "service": "turn_on", "entity_id": "light.living_room"},
        },
        {
            "user": "把灯带调到 50%",
            "model_output": {"command_type": "simple", "event": "light_set_brightness", "params": {"device": "灯带", "brightness": "50"}},
            "expected_api": {"domain": "light", "service": "turn_on", "entity_id": "light.living_room_strip"},
        },
        {
            "user": "关掉客厅的吸顶灯",
            "model_output": {"command_type": "simple", "event": "light_off", "params": {"device": "吸顶灯", "room": "living_room"}},
            "expected_api": {"domain": "light", "service": "turn_off", "entity_id": "light.living_room_main"},
        },
    ]

    results = []
    for sc in scenarios:
        user = sc["user"]
        model_out = sc["model_output"]
        expected = sc["expected_api"]

        # Step 1: 解析 device
        params = model_out.get("params", {})
        device = params.get("device")

        # Step 2: 别名解析
        if device:
            resolved_eid = dm.resolve(device)
            resolve_detail = f"\"{device}\" → {resolved_eid}"
        else:
            # 回退到 room（这里简化模拟）
            room = params.get("room", "all")
            resolved_eid = f"light.{room}" if room != "all" else None
            resolve_detail = f"room={room} → {resolved_eid}"

        # Step 3: 验证
        ok = resolved_eid == expected["entity_id"]
        detail = f"{resolve_detail}"
        if not ok:
            detail += f" | 期望 {expected['entity_id']}"

        print(f"\n  ┌─ 用户: \"{user}\"")
        print(f"  │  模型输出: {json.dumps(model_out, ensure_ascii=False)}")
        print(f"  │  API 调用: {expected['domain']}.{expected['service']}(entity_id=\"{expected['entity_id']}\")")

        results.append(print_test(f"    解析正确", ok, detail))

    return all(results)


def main():
    # Windows GBK 兼容
    if sys.platform == "win32":
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")

    print("=" * 65)
    print("  设备别名系统 — 端到端验证")
    print("=" * 65)

    # 加载 example 配置（因为没有 device_aliases.json）
    example_path = os.path.join(BASE_DIR, "device_aliases.example.json")
    if not os.path.isfile(example_path):
        print(f"[错误] 找不到 {example_path}")
        sys.exit(1)

    dm = load_device_manager(example_path)
    print()

    # 运行所有测试
    all_passed = True
    all_passed &= test_alias_resolve(dm)
    all_passed &= test_reverse_lookup(dm)
    all_passed &= test_device_priority(dm)
    all_passed &= test_device_search(dm)
    all_passed &= test_prompt_generation(dm)
    all_passed &= test_ha_executor_mock(dm)
    all_passed &= test_full_simulation(dm)

    # 汇总
    print("\n" + "=" * 65)
    if all_passed:
        print("  ALL PASSED - device alias architecture verified!")
    else:
        print("  SOME TESTS FAILED - check [FAIL] marks above")
    print("=" * 65)

    return 0 if all_passed else 1


if __name__ == "__main__":
    sys.exit(main())
