# -*- coding: utf-8 -*-
"""
智能家居训练数据生成器 v2
========================
严格按 system prompt 规范生成，每个 JSON 输出都包含 command_type 字段。
目标：~1200 条，覆盖所有 command_type，类别均衡。

用法：
    python generate_train_data.py
    python generate_train_data.py --count 2000   # 自定义总量
"""

import json
import os
import random
import argparse
from copy import deepcopy

random.seed(42)

# ── System Prompt（精简版——小模型不需要过多示例，训练数据本身就是示例）──
SYSTEM_PROMPT = (
    "你是智能家居助手。根据用户输入判断意图并输出对应格式：\n"
    "1. 设备控制相关 → 输出 JSON，必须包含 command_type 字段\n"
    "   command_type 可选值：simple / chain / timer / condition / delay / cancel\n"
    "2. 非设备控制（日常对话、闲聊、问询等）→ 用自然语言直接回复"
)

# ── 设备与参数 ──
ROOMS = ["客厅", "卧室", "厨房", "卫生间", "书房", "阳台", "走廊"]
ROOM_MAP = {
    "客厅": "living_room", "卧室": "bedroom", "厨房": "kitchen",
    "卫生间": "bathroom", "书房": "study", "阳台": "balcony", "走廊": "hallway",
    "所有": "all", "全部": "all", "全屋": "all",
}

A_EVENTS = [
    "tv_on", "tv_off", "ac_off", "curtain_on", "curtain_off",
    "speaker_play", "speaker_pause", "speaker_stop", "speaker_next", "speaker_prev",
    "robot_start", "robot_charge", "fan_on", "fan_off",
    "humidifier_on", "humidifier_off", "purifier_on", "purifier_off",
]

B_EVENTS = {
    "light_on": ["room"],
    "light_off": ["room"],
    "light_set_brightness": ["room", "brightness"],
    "light_set_color": ["room", "color"],
    "ac_on_cool": ["temp"],
    "ac_on_heat": ["temp"],
    "ac_set_temp": ["temp"],
    "ac_set_mode": ["mode"],
    "ac_set_fan": ["speed"],
    "curtain_set_position": ["position"],
    "speaker_set_volume": ["volume"],
    "tv_set_channel": ["channel"],
    "tv_set_volume": ["volume"],
    "robot_set_area": ["area"],
    "fan_set_speed": ["speed"],
    "humidifier_set_level": ["level"],
    "purifier_set_speed": ["speed"],
}

SCENES = ["scene_home", "scene_away", "scene_sleep", "scene_movie", "scene_reading"]

TIMES_ABSOLUTE = [
    "06:00", "07:00", "07:30", "08:00", "08:30", "09:00", "10:00", "11:00",
    "12:00", "13:00", "14:00", "15:00", "16:00", "17:00", "18:00", "18:30",
    "19:00", "20:00", "21:00", "21:30", "22:00", "22:30", "23:00",
]
TIMES_RELATIVE = [
    ("早上6点", "06:00"), ("早上7点", "07:00"), ("早上8点", "08:00"),
    ("上午9点", "09:00"), ("中午12点", "12:00"), ("下午1点", "13:00"),
    ("下午2点", "14:00"), ("下午3点", "15:00"), ("下午4点", "16:00"),
    ("下午5点", "17:00"), ("下午6点", "18:00"), ("晚上7点", "19:00"),
    ("晚上8点", "20:00"), ("晚上9点", "21:00"), ("晚上10点", "22:00"),
    ("晚上11点", "23:00"), ("半夜12点", "00:00"),
]
REPEATS = ["once", "daily", "weekday", "weekend"]
REPEAT_CN = {
    "once": "一次", "daily": "每天", "weekday": "工作日", "weekend": "周末",
}

SENSORS = [
    ("temperature", ">", 28, "温度超过28度"),
    ("temperature", ">", 30, "温度超过30度"),
    ("temperature", "<", 18, "温度低于18度"),
    ("temperature", "<", 15, "温度低于15度"),
    ("humidity", ">", 70, "湿度超过70%"),
    ("humidity", "<", 40, "湿度低于40%"),
    ("humidity", "<", 30, "湿度低于30%"),
    ("weather", "==", "rain", "下雨"),
    ("weather", "==", "sunny", "出太阳"),
    ("air_quality", ">", 150, "空气质量差"),
    ("light", "<", 200, "光线太暗"),
    ("pm25", ">", 100, "PM2.5超标"),
]

BRIGHTNESS = ["10", "20", "30", "50", "70", "80", "100"]
COLORS = ["白色", "暖白", "暖黄", "蓝色", "红色", "绿色", "紫色"]
TEMPERATURES = ["16", "18", "20", "22", "24", "25", "26", "27", "28"]
AC_MODES = ["cool", "heat", "auto", "dry"]
AC_MODE_CN = {"cool": "制冷", "heat": "制热", "auto": "自动", "dry": "除湿"}
AC_FANS = ["low", "medium", "high", "auto"]
AC_FAN_CN = {"low": "低风", "medium": "中风", "high": "高风", "auto": "自动"}
SPEEDS = ["low", "medium", "high"]
SPEED_CN = {"low": "低速", "medium": "中速", "high": "高速"}
VOLUMES = ["10", "20", "30", "50", "70", "100"]
POSITIONS = ["10", "30", "50", "70", "100"]
CHANNELS = ["1", "5", "10", "20", "CCTV-1", "CCTV-5", "CCTV-6"]

# ── 自然语言回复模板（日常对话）──
NL_GREETING = [
    "你好呀！有什么我可以帮你的吗？",
    "你好！我是你的智能家居助手，随时待命。",
    "嗨，今天过得怎么样？",
    "你好！需要我帮你控制什么设备吗？",
    "早上好！今天有什么计划吗？",
    "下午好！有什么需要帮忙的吗？",
    "晚上好！辛苦了一天，需要调节一下家居环境吗？",
]

NL_CHAT = [
    "我理解你的意思，还有什么想聊的吗？",
    "说得有道理呢。",
    "嗯嗯，确实是这样。",
    "这个问题挺有意思的。",
    "我不太确定，但可以帮你查查。",
    "我也是这么想的。",
    "哈哈，你说的对。",
]

NL_QUESTION = [
    "这个问题我需要查一下才能回答你。",
    "我主要负责智能家居控制，不太擅长回答这类问题。",
    "这个我不太了解，不如问我关于设备控制的问题吧。",
    "建议你用搜索引擎查一下，可能会有更准确的答案。",
    "作为智能家居助手，我更擅长帮你控制家电设备。",
]

NL_EMOTION = [
    "别不开心啦，要不要我帮你调整一下灯光，让氛围好一点？",
    "我能理解你的感受，需要我帮你做些什么来放松一下吗？",
    "没关系的，有什么需要帮忙的随时告诉我。",
    "辛苦了！要不要我帮你调个舒适的场景模式？",
    "加油！需要我帮你放点音乐放松一下吗？",
]

NL_THANKS = [
    "不客气！随时找我帮忙。",
    "不用谢，这是我应该做的。",
    "没问题，还有什么需要的吗？",
    "很高兴能帮到你！",
]

NL_UNKNOWN = [
    "抱歉，我暂时还不支持这个功能。目前我可以帮你控制灯光、空调、窗帘、电视等设备。",
    "这个指令我不太理解，你能换一种说法吗？",
    "我目前只能控制智能家居设备，这个超出了我的能力范围。",
    "不好意思，我还不会做这个。你可以试试让我控制家电设备。",
]


def make_sample(user: str, assistant: str) -> dict:
    """构造一条训练样本。"""
    return {
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user},
            {"role": "assistant", "content": assistant},
        ]
    }


def _room() -> str:
    return random.choice(ROOMS)


def _room_param(room_cn: str = None) -> dict:
    r = room_cn or _room()
    return {"room": ROOM_MAP[r]}


# ═══════════════════════════════════════════════════════
# 1. SIMPLE — 简单控制
# ═══════════════════════════════════════════════════════
def gen_simple_a() -> list:
    """A 类事件（固定参数）：~80 条"""
    samples = []
    event_cn = {
        "tv_on": ("开电视", "打开电视", "电视打开"),
        "tv_off": ("关电视", "关闭电视", "把电视关了"),
        "ac_off": ("关空调", "关掉空调", "空调关了"),
        "curtain_on": ("开窗帘", "拉开窗帘", "把窗帘打开"),
        "curtain_off": ("关窗帘", "拉上窗帘", "把窗帘关上"),
        "speaker_play": ("播放音乐", "放首歌", "音乐播放"),
        "speaker_pause": ("暂停音乐", "暂停播放"),
        "speaker_stop": ("停止播放", "关掉音乐", "停止音乐"),
        "speaker_next": ("下一首", "切歌", "换一首歌"),
        "speaker_prev": ("上一首", "切回上一首"),
        "robot_start": ("开始扫地", "启动扫地机器人", "扫地机器人开始工作"),
        "robot_charge": ("扫地机器人回充", "让机器人充电"),
        "fan_on": ("开风扇", "打开风扇"),
        "fan_off": ("关风扇", "关掉风扇"),
        "humidifier_on": ("开加湿器", "打开加湿器"),
        "humidifier_off": ("关加湿器", "关掉加湿器"),
        "purifier_on": ("开净化器", "打开空气净化器"),
        "purifier_off": ("关净化器", "关掉空气净化器"),
    }

    for event, phrases in event_cn.items():
        for phrase in random.sample(phrases, min(len(phrases), random.randint(1, 3))):
            # 50% 概率带房间
            if random.random() < 0.5:
                room = _room()
                user = f"{room}{phrase}"
                if event in ("light_on", "light_off") or "light" not in event:
                    output = json.dumps({"command_type": "simple", "event": event, "params": _room_param(room)}, ensure_ascii=False)
                else:
                    output = json.dumps({"command_type": "simple", "event": event}, ensure_ascii=False)
                samples.append(make_sample(user, output))
            # 无房间版本
            user = phrase
            output = json.dumps({"command_type": "simple", "event": event}, ensure_ascii=False)
            samples.append(make_sample(user, output))
            # 额外变体：加"帮我"、"请"等前缀
            if random.random() < 0.5:
                prefix = random.choice(["帮我", "请", "麻烦"])
                samples.append(make_sample(f"{prefix}{phrase}", output))
    return samples


def gen_simple_b() -> list:
    """B 类事件（有参数槽位）：~150 条"""
    samples = []

    # light_on / light_off + room
    for event in ["light_on", "light_off"]:
        action = "开灯" if event == "light_on" else "关灯"
        for room in ROOMS:
            samples.append(make_sample(
                f"{room}{action}",
                json.dumps({"command_type": "simple", "event": event, "params": _room_param(room)}, ensure_ascii=False)
            ))
        samples.append(make_sample(f"把所有的灯{'开' if event == 'light_on' else '关'}了",
            json.dumps({"command_type": "simple", "event": event, "params": {"room": "all"}}, ensure_ascii=False)))

    # light_set_brightness
    for room in random.sample(ROOMS, 4):
        for b in random.sample(BRIGHTNESS, 3):
            samples.append(make_sample(
                f"把{room}的灯光亮度调到{b}%",
                json.dumps({"command_type": "simple", "event": "light_set_brightness", "params": {**_room_param(room), "brightness": b}}, ensure_ascii=False)
            ))
    samples.append(make_sample("灯光调亮一点", json.dumps({"command_type": "simple", "event": "light_set_brightness", "params": {"brightness": "80"}}, ensure_ascii=False)))
    samples.append(make_sample("灯光调暗一些", json.dumps({"command_type": "simple", "event": "light_set_brightness", "params": {"brightness": "30"}}, ensure_ascii=False)))

    # light_set_color
    for room in random.sample(ROOMS, 3):
        for color in random.sample(COLORS, 3):
            samples.append(make_sample(
                f"{room}灯光调成{color}",
                json.dumps({"command_type": "simple", "event": "light_set_color", "params": {**_room_param(room), "color": color}}, ensure_ascii=False)
            ))

    # ac_on_cool / ac_on_heat + temp
    for event, action in [("ac_on_cool", "制冷"), ("ac_on_heat", "制热")]:
        for temp in random.sample(TEMPERATURES, 4):
            room = _room() if random.random() < 0.5 else None
            user = f"空调{action}{temp}度" + (f" {room}" if room else "")
            params = {"temp": temp}
            if room:
                params.update(_room_param(room))
            samples.append(make_sample(user, json.dumps({"command_type": "simple", "event": event, "params": params}, ensure_ascii=False)))

    # ac_set_temp
    for temp in random.sample(TEMPERATURES, 3):
        samples.append(make_sample(f"空调温度设到{temp}度", json.dumps({"command_type": "simple", "event": "ac_set_temp", "params": {"temp": temp}}, ensure_ascii=False)))

    # ac_set_mode
    for mode, cn in AC_MODE_CN.items():
        samples.append(make_sample(f"空调调成{cn}模式", json.dumps({"command_type": "simple", "event": "ac_set_mode", "params": {"mode": mode}}, ensure_ascii=False)))

    # ac_set_fan
    for fan, cn in AC_FAN_CN.items():
        samples.append(make_sample(f"空调风量调到{cn}", json.dumps({"command_type": "simple", "event": "ac_set_fan", "params": {"speed": fan}}, ensure_ascii=False)))

    # curtain_set_position
    for pos in random.sample(POSITIONS, 3):
        room = _room()
        samples.append(make_sample(
            f"{room}窗帘开到{pos}%",
            json.dumps({"command_type": "simple", "event": "curtain_set_position", "params": {**_room_param(room), "position": pos}}, ensure_ascii=False)
        ))
    samples.append(make_sample("窗帘开一半", json.dumps({"command_type": "simple", "event": "curtain_set_position", "params": {"position": "50"}}, ensure_ascii=False)))
    samples.append(make_sample("窗帘全部拉开", json.dumps({"command_type": "simple", "event": "curtain_on"}, ensure_ascii=False)))

    # speaker_set_volume
    for vol in random.sample(VOLUMES, 3):
        samples.append(make_sample(f"音量调到{vol}", json.dumps({"command_type": "simple", "event": "speaker_set_volume", "params": {"volume": vol}}, ensure_ascii=False)))
    samples.append(make_sample("声音大一点", json.dumps({"command_type": "simple", "event": "speaker_set_volume", "params": {"volume": "70"}}, ensure_ascii=False)))
    samples.append(make_sample("声音小一点", json.dumps({"command_type": "simple", "event": "speaker_set_volume", "params": {"volume": "20"}}, ensure_ascii=False)))

    # tv_set_channel
    for ch in random.sample(CHANNELS, 3):
        samples.append(make_sample(f"电视切到{ch}台", json.dumps({"command_type": "simple", "event": "tv_set_channel", "params": {"channel": ch}}, ensure_ascii=False)))

    # fan_set_speed
    for speed, cn in SPEED_CN.items():
        samples.append(make_sample(f"风扇风速调到{cn}", json.dumps({"command_type": "simple", "event": "fan_set_speed", "params": {"speed": speed}}, ensure_ascii=False)))

    # humidifier_set_level
    for level in ["1", "2", "3"]:
        samples.append(make_sample(f"加湿器调到{level}档", json.dumps({"command_type": "simple", "event": "humidifier_set_level", "params": {"level": level}}, ensure_ascii=False)))

    # purifier_set_speed
    for speed, cn in SPEED_CN.items():
        samples.append(make_sample(f"净化器风速调到{cn}", json.dumps({"command_type": "simple", "event": "purifier_set_speed", "params": {"speed": speed}}, ensure_ascii=False)))

    # scene
    scene_cn = {
        "scene_home": "回家模式", "scene_away": "离家模式",
        "scene_sleep": "睡眠模式", "scene_movie": "观影模式", "scene_reading": "阅读模式",
    }
    for event, cn in scene_cn.items():
        for phrase in [f"打开{cn}", f"切换到{cn}", f"启用{cn}"]:
            samples.append(make_sample(phrase, json.dumps({"command_type": "simple", "event": event}, ensure_ascii=False)))

    return samples


# ═══════════════════════════════════════════════════════
# 2. CHAIN — 连锁动作
# ═══════════════════════════════════════════════════════
def gen_chain() -> list:
    samples = []
    chains = [
        (["开灯", "开空调"], [{"event": "light_on"}, {"event": "ac_on_cool"}]),
        (["开灯", "关窗帘"], [{"event": "light_on"}, {"event": "curtain_off"}]),
        (["开灯", "开电视"], [{"event": "light_on"}, {"event": "tv_on"}]),
        (["关灯", "关空调"], [{"event": "light_off"}, {"event": "ac_off"}]),
        (["关电视", "关灯"], [{"event": "tv_off"}, {"event": "light_off"}]),
        (["开空调", "关窗户"], [{"event": "ac_on_cool"}, {"event": "curtain_off"}]),
        (["关空调", "开窗"], [{"event": "ac_off"}, {"event": "curtain_on"}]),
        (["开加湿器", "开空调"], [{"event": "humidifier_on"}, {"event": "ac_on_cool"}]),
        (["关音响", "开灯"], [{"event": "speaker_stop"}, {"event": "light_on"}]),
        (["开风扇", "开灯"], [{"event": "fan_on"}, {"event": "light_on"}]),
        (["关所有灯", "关电视", "关空调"], [{"event": "light_off"}, {"event": "tv_off"}, {"event": "ac_off"}]),
        (["开灯", "开电视", "关窗帘"], [{"event": "light_on"}, {"event": "tv_on"}, {"event": "curtain_off"}]),
        (["关灯", "关电视", "关空调", "关窗帘"], [{"event": "light_off"}, {"event": "tv_off"}, {"event": "ac_off"}, {"event": "curtain_off"}]),
        (["开净化器", "关窗"], [{"event": "purifier_on"}, {"event": "curtain_off"}]),
        (["播放音乐", "灯光调暗"], [{"event": "speaker_play"}, {"event": "light_set_brightness", "params": {"brightness": "20"}}]),
        (["空调制冷26度", "关窗帘"], [{"event": "ac_on_cool", "params": {"temp": "26"}}, {"event": "curtain_off"}]),
        (["开客厅灯和卧室灯"], [{"event": "light_on", "params": {"room": "living_room"}}, {"event": "light_on", "params": {"room": "bedroom"}}]),
        (["把卧室灯和客厅灯都关了"], [{"event": "light_off", "params": {"room": "bedroom"}}, {"event": "light_off", "params": {"room": "living_room"}}]),
        (["关掉电视和音响"], [{"event": "tv_off"}, {"event": "speaker_stop"}]),
        (["把窗帘打开，灯光调亮一点"], [{"event": "curtain_on"}, {"event": "light_set_brightness", "params": {"brightness": "80"}}]),
        (["太热了，开空调和风扇"], [{"event": "ac_on_cool"}, {"event": "fan_on"}]),
        (["准备睡觉了，关灯关电视关空调"], [{"event": "light_off"}, {"event": "tv_off"}, {"event": "ac_off"}]),
        (["看电影模式，关灯关窗帘开电视"], [{"event": "light_off"}, {"event": "curtain_off"}, {"event": "tv_on"}]),
        (["我回来了，开灯开窗帘开空调"], [{"event": "light_on"}, {"event": "curtain_on"}, {"event": "ac_on_cool"}]),
        (["开灯和净化器"], [{"event": "light_on"}, {"event": "purifier_on"}]),
        (["关灯关电视关音响"], [{"event": "light_off"}, {"event": "tv_off"}, {"event": "speaker_stop"}]),
        (["开空调制冷关窗帘"], [{"event": "ac_on_cool"}, {"event": "curtain_off"}]),
        (["卧室灯和书房灯都打开"], [{"event": "light_on", "params": {"room": "bedroom"}}, {"event": "light_on", "params": {"room": "study"}}]),
    ]

    for phrases, actions in chains:
        # 组合说法
        if len(phrases) == 2:
            user_templates = [
                f"{phrases[0]}，{phrases[1]}",
                f"{phrases[0]}还有{phrases[1]}",
                f"帮我把{phrases[0]}和{phrases[1]}都弄一下",
                f"同时{phrases[0]}和{phrases[1]}",
            ]
        elif len(phrases) == 3:
            user_templates = [
                f"{phrases[0]}，{phrases[1]}，{phrases[2]}",
                f"帮我{phrases[0]}、{phrases[1]}、{phrases[2]}",
            ]
        else:
            user_templates = [phrases[0]]
            if len(phrases) >= 4:
                user_templates.append("、".join(phrases))

        for user in random.sample(user_templates, min(len(user_templates), random.randint(2, 4))):
            output = json.dumps({"command_type": "chain", "actions": actions}, ensure_ascii=False)
            samples.append(make_sample(user, output))

    return samples


# ═══════════════════════════════════════════════════════
# 3. TIMER — 定时任务
# ═══════════════════════════════════════════════════════
def gen_timer() -> list:
    samples = []

    # 单一事件的定时任务
    timer_events = [
        ("开灯", [{"event": "light_on"}]),
        ("关灯", [{"event": "light_off"}]),
        ("开空调", [{"event": "ac_on_cool"}]),
        ("关空调", [{"event": "ac_off"}]),
        ("开窗帘", [{"event": "curtain_on"}]),
        ("关窗帘", [{"event": "curtain_off"}]),
        ("关电视", [{"event": "tv_off"}]),
        ("开始扫地", [{"event": "robot_start"}]),
        ("停止扫地", [{"event": "robot_charge"}]),
        ("播放音乐", [{"event": "speaker_play"}]),
        ("开加湿器", [{"event": "humidifier_on"}]),
        ("开净化器", [{"event": "purifier_on"}]),
    ]

    # 控制总量：随机抽取时间点，每个时间点若干事件
    selected_times = random.sample(TIMES_RELATIVE, 10)
    for time_cn, time_val in selected_times:
        selected_events = random.sample(timer_events, random.randint(3, 5))
        for action, actions in selected_events:
            room = _room() if random.random() < 0.3 else None

            # 一次
            user = f"{time_cn}{action}" + (f" {room}" if room else "")
            params = {}
            if room:
                params.update(_room_param(room))
            if params:
                actions_with_params = [{**a, "params": params} if "params" not in a else a for a in deepcopy(actions)]
            else:
                actions_with_params = actions
            samples.append(make_sample(user, json.dumps({
                "command_type": "timer", "trigger_time": time_val, "repeat": "once", "actions": actions_with_params
            }, ensure_ascii=False)))

            # 每天（35% 概率）
            if random.random() < 0.35:
                hour_min = time_val.split(":")
                h = int(hour_min[0])
                period = ""
                if h < 6: period = "凌晨"
                elif h < 9: period = "早上"
                elif h < 12: period = "上午"
                elif h == 12: period = "中午"
                elif h < 18: period = "下午"
                elif h < 19: period = "傍晚"
                else: period = "晚上"
                user2 = f"每天{period}{h if h > 0 else 12}点{''.join(hour_min[1:]) if hour_min[1] != '00' else ''}{action}"
                samples.append(make_sample(user2, json.dumps({
                    "command_type": "timer", "trigger_time": time_val, "repeat": "daily", "actions": actions_with_params
                }, ensure_ascii=False)))

            # 工作日（20% 概率）
            if random.random() < 0.2:
                samples.append(make_sample(f"工作日{time_cn}{action}", json.dumps({
                    "command_type": "timer", "trigger_time": time_val, "repeat": "weekday", "actions": actions_with_params
                }, ensure_ascii=False)))

    # 带参数的定时任务
    samples.append(make_sample("每天早上7点空调制冷24度", json.dumps({
        "command_type": "timer", "trigger_time": "07:00", "repeat": "daily",
        "actions": [{"event": "ac_on_cool", "params": {"temp": "24"}}]
    }, ensure_ascii=False)))
    samples.append(make_sample("晚上10点把灯光调到20%", json.dumps({
        "command_type": "timer", "trigger_time": "22:00", "repeat": "once",
        "actions": [{"event": "light_set_brightness", "params": {"brightness": "20"}}]
    }, ensure_ascii=False)))
    samples.append(make_sample("每天晚上9点关掉所有灯和电视", json.dumps({
        "command_type": "timer", "trigger_time": "21:00", "repeat": "daily",
        "actions": [{"event": "light_off"}, {"event": "tv_off"}]
    }, ensure_ascii=False)))

    # 时间段
    samples.append(make_sample("下午3点到5点开空气净化器", json.dumps({
        "command_type": "timer", "trigger_time": "15:00-17:00", "repeat": "once",
        "actions": [{"event": "purifier_on"}]
    }, ensure_ascii=False)))

    return samples


# ═══════════════════════════════════════════════════════
# 4. CONDITION — 条件任务
# ═══════════════════════════════════════════════════════
def gen_condition() -> list:
    samples = []

    cond_actions = {
        "temperature": [("ac_on_cool", "开空调制冷"), ("ac_on_heat", "开空调制热"), ("fan_on", "开风扇")],
        "humidity": [("humidifier_on", "开加湿器"), ("humidifier_off", "关加湿器")],
        "weather": [("curtain_off", "关窗户"), ("curtain_on", "开窗")],
        "air_quality": [("purifier_on", "开净化器"), ("curtain_off", "关窗户")],
        "light": [("light_on", "开灯"), ("light_set_brightness", "调亮灯光")],
        "pm25": [("purifier_on", "开净化器"), ("curtain_off", "关窗户")],
    }

    for sensor, op, val, desc in SENSORS:
        if sensor not in cond_actions:
            continue
        for event, action_cn in cond_actions[sensor]:
            # 只取 1-2 种表述
            templates = [
                f"如果{desc}就{action_cn}",
                f"{desc}的时候{action_cn}",
                f"当{desc}时，自动{action_cn}",
                f"检测到{desc}就{action_cn}",
            ]
            for template in random.sample(templates, random.randint(1, 2)):
                condition = {"sensor": sensor, "operator": op, "value": val} if op in (">", "<") else {"sensor": sensor, "value": val}
                action_obj = {"event": event}
                if event == "light_set_brightness":
                    action_obj["params"] = {"brightness": "80"}
                samples.append(make_sample(template, json.dumps({
                    "command_type": "condition", "conditions": [condition], "actions": [action_obj]
                }, ensure_ascii=False)))

    # 多条件
    samples.append(make_sample("如果温度超过30度且湿度低于40%就开空调和加湿器", json.dumps({
        "command_type": "condition",
        "conditions": [{"sensor": "temperature", "operator": ">", "value": 30}, {"sensor": "humidity", "operator": "<", "value": 40}],
        "actions": [{"event": "ac_on_cool"}, {"event": "humidifier_on"}]
    }, ensure_ascii=False)))
    samples.append(make_sample("下雨或者PM2.5超标时关窗并开净化器", json.dumps({
        "command_type": "condition",
        "conditions": [{"sensor": "weather", "value": "rain"}, {"sensor": "pm25", "operator": ">", "value": 100}],
        "actions": [{"event": "curtain_off"}, {"event": "purifier_on"}]
    }, ensure_ascii=False)))
    samples.append(make_sample("空气质量差的时候关窗帘并且开净化器", json.dumps({
        "command_type": "condition",
        "conditions": [{"sensor": "air_quality", "operator": ">", "value": 150}],
        "actions": [{"event": "curtain_off"}, {"event": "purifier_on"}]
    }, ensure_ascii=False)))

    # 场景类条件
    samples.append(make_sample("天黑了自动开灯", json.dumps({
        "command_type": "condition",
        "conditions": [{"sensor": "light", "operator": "<", "value": 200}],
        "actions": [{"event": "light_on"}]
    }, ensure_ascii=False)))
    samples.append(make_sample("外面好热就关窗帘开空调", json.dumps({
        "command_type": "condition",
        "conditions": [{"sensor": "temperature", "operator": ">", "value": 35}],
        "actions": [{"event": "curtain_off"}, {"event": "ac_on_cool"}]
    }, ensure_ascii=False)))

    return samples


# ═══════════════════════════════════════════════════════
# 5. DELAY — 延时任务
# ═══════════════════════════════════════════════════════
def gen_delay() -> list:
    samples = []
    delay_events = [
        ("关灯", [{"event": "light_off"}]),
        ("关电视", [{"event": "tv_off"}]),
        ("关空调", [{"event": "ac_off"}]),
        ("关掉所有灯", [{"event": "light_off"}]),
        ("停止音乐", [{"event": "speaker_stop"}]),
        ("关净化器", [{"event": "purifier_off"}]),
    ]

    delay_minutes = [1, 5, 10, 15, 20, 30, 45, 60, 90, 120]
    for minutes in delay_minutes:
        for action, actions in delay_events:
            templates = [
                f"{minutes}分钟后{action}",
                f"过{minutes}分钟{action}",
                f"延时{minutes}分钟{action}",
            ]
            user = random.choice(templates)
            samples.append(make_sample(user, json.dumps({
                "command_type": "delay", "delay_minutes": minutes, "actions": actions
            }, ensure_ascii=False)))

    # 特殊说法
    samples.append(make_sample("半小时后关灯", json.dumps({
        "command_type": "delay", "delay_minutes": 30, "actions": [{"event": "light_off"}]
    }, ensure_ascii=False)))
    samples.append(make_sample("一分钟后关电视", json.dumps({
        "command_type": "delay", "delay_minutes": 1, "actions": [{"event": "tv_off"}]
    }, ensure_ascii=False)))
    samples.append(make_sample("等10分钟再关空调", json.dumps({
        "command_type": "delay", "delay_minutes": 10, "actions": [{"event": "ac_off"}]
    }, ensure_ascii=False)))
    samples.append(make_sample("两小时后关掉所有设备", json.dumps({
        "command_type": "delay", "delay_minutes": 120, "actions": [{"event": "light_off"}, {"event": "tv_off"}, {"event": "ac_off"}]
    }, ensure_ascii=False)))

    return samples


# ═══════════════════════════════════════════════════════
# 6. CANCEL — 取消任务
# ═══════════════════════════════════════════════════════
def gen_cancel() -> list:
    samples = []
    cancel_phrases = [
        ("取消定时任务", "最近的定时任务"),
        ("取消刚才的定时", "最近的定时任务"),
        ("那个定时不要了", "最近的定时任务"),
        ("取消", "最近的定时任务"),
        ("把定时关了", "最近的定时任务"),
        ("取消所有的定时任务", "所有定时任务"),
        ("取消每天早上8点的闹钟", "每天 08:00 的定时任务"),
        ("取消工作日开空调的定时", "工作日空调定时"),
        ("把刚才设置的延时取消掉", "最近的延时任务"),
        ("撤销刚才的操作", "最近的定时任务"),
        ("算了不要了", "最近的定时任务"),
        ("取消条件任务", "最近的条件任务"),
        ("撤回刚才的指令", "最近的定时任务"),
        ("不要刚才那个了", "最近的定时任务"),
        ("刚才的定时取消一下", "最近的定时任务"),
        ("取消晚上10点关灯的定时", "22:00 关灯定时"),
        ("取消每天开窗帘的任务", "每日窗帘定时"),
        ("取消所有延时任务", "所有延时任务"),
        ("刚才设置的条件触发删掉", "最近的条件任务"),
        ("取消扫地机器人定时", "扫地机器人定时"),
        ("把之前设的定时全取消了", "所有定时任务"),
        ("停止定时", "最近的定时任务"),
        ("关掉自动执行", "最近的条件任务"),
        ("不要自动关灯了", "关灯定时"),
        ("取消空调定时开关", "空调定时"),
    ]
    for user, target in cancel_phrases:
        samples.append(make_sample(user, json.dumps({
            "command_type": "cancel", "target": target
        }, ensure_ascii=False)))
    return samples


# ═══════════════════════════════════════════════════════
# 7. NATURAL LANGUAGE — 日常对话
# ═══════════════════════════════════════════════════════
def gen_natural_language() -> list:
    samples = []

    # 问候
    greetings = ["你好", "嗨", "hello", "早上好", "下午好", "晚上好", "早上好呀", "在吗", "嘿"]
    for g in greetings:
        samples.append(make_sample(g, random.choice(NL_GREETING)))

    # 闲聊
    chat_inputs = [
        "今天天气怎么样", "你是谁", "你能做什么", "你叫什么名字",
        "今天星期几", "今天几号", "你喜欢什么", "讲个笑话",
        "你好吗", "你吃饭了吗", "你在干嘛", "你是机器人吗",
        "你会什么", "你真棒", "哈哈", "嗯嗯", "随便",
        "不知道", "什么", "啊", "哦", "好的好的",
        "就是这样", "啊对对对", "哈哈哈哈",
    ]
    for c in chat_inputs:
        samples.append(make_sample(c, random.choice(NL_CHAT)))

    # 情感
    emotion_inputs = [
        "我不开心", "我好累", "今天好烦", "好无聊啊",
        "我今天心情不好", "今天加班好晚", "好开心",
        "谢谢你", "辛苦了", "我好喜欢这个灯光",
        "谢谢你帮我", "你真贴心", "太棒了",
    ]
    for e in emotion_inputs:
        if "谢" in e or "棒" in e or "贴心" in e:
            samples.append(make_sample(e, random.choice(NL_THANKS)))
        else:
            samples.append(make_sample(e, random.choice(NL_EMOTION)))

    # 超出能力范围
    oob_inputs = [
        "帮我查一下股票行情", "帮我点个外卖", "帮我查一下天气",
        "帮我定个闹钟", "帮我发个微信给妈妈", "帮我拍张照",
        "帮我打个车", "帮我充话费", "帮我查一下快递到哪了",
        "翻译成英文：你好世界", "帮我算一下123加456",
        "帮我搜一下附近有什么好吃的", "帮我写一封邮件",
        "帮我下载一个APP", "帮我洗衣服", "帮我遛狗",
        "帮我倒杯水", "设置WiFi密码", "帮我发条朋友圈",
        "帮我查个快递", "播放一下我昨天的录音", "帮我给妈妈打个电话",
        "查一下附近的加油站", "查一下去机场的路线", "订一张机票",
        "今天新闻有什么", "帮我查一下汇率", "帮我设个倒计时",
        "帮我记一下买个牛奶", "帮我定个酒店", "查一下附近的电影院",
        "帮我做一个PPT", "帮我算一下房贷利率", "帮我做个PPT",
        "明天提醒我开会", "设置一下闹钟", "帮我设个倒计时",
        "帮我查一下股票代码600519", "翻译一下这段话",
        "帮我写一首诗", "今天有什么好看的电视剧",
        "查一下明天的天气", "帮我搜一下附近有什么好玩的",
        "帮我叫一下外卖", "帮我预约挂号", "播放收音机",
    ]
    for o in oob_inputs:
        samples.append(make_sample(o, random.choice(NL_UNKNOWN)))

    # 设备外控制（event: null 的旧数据 → 改为自然语言）
    device_oob = [
        "打开车库门", "打开冰箱", "打开微波炉", "启动洗碗机",
        "启动烘干机", "打开电磁炉", "关闭烤箱", "电饭煲开始煮饭",
        "给手机充电", "打开电脑", "打开蓝牙音箱", "播放收音机",
        "打开摄像头", "关掉路由器", "打开热水器的",
        "把门锁上", "帮我开一下门", "把窗户打开",
        "关上窗户", "打开花园的灯", "把车库里灯打开",
        "关掉洗衣机", "把洗碗机启动一下", "关闭微波炉",
        "把充电桩打开", "微波炉热一下饭", "洗碗机打开",
        "洗衣机开始洗", "烤箱预热", "把花浇水",
        "喂一下猫", "电饭煲开始煮饭",
    ]
    for d in device_oob:
        samples.append(make_sample(d, random.choice(NL_UNKNOWN)))

    # ⭐ 智能家居状态查询 → 自然语言（不是设备控制指令！）
    device_queries = [
        ("空调开了多久了", "抱歉，我目前无法查询设备的运行时长。"),
        ("现在室内温度多少", "抱歉，我目前无法直接读取传感器数据。"),
        ("室内湿度是多少", "抱歉，我目前无法查询湿度信息。"),
        ("灯开着吗", "抱歉，我目前无法查询设备开关状态。"),
        ("空调现在多少度", "抱歉，我暂时无法查询空调的当前设定温度。"),
        ("今天开了几次灯", "抱歉，我目前没有设备操作记录查询功能。"),
        ("净化器在工作吗", "抱歉，我无法查询净化器的运行状态。"),
        ("窗帘是开着还是关着", "抱歉，我目前无法查询窗帘的状态。"),
        ("空调费了多少电", "抱歉，我目前无法统计设备用电量。"),
        ("上次关灯是什么时候", "抱歉，我目前没有操作历史记录功能。"),
        ("风扇开到几档了", "抱歉，我无法查询风扇的当前档位。"),
        ("扫地机器人扫完了没", "抱歉，我无法查询扫地机器人的工作进度。"),
        ("室外温度多少", "抱歉，我目前无法获取室外温度信息。"),
        ("空气质量怎么样", "抱歉，我目前无法查询空气质量数据。"),
        ("加湿器水箱还有多少水", "抱歉，我无法查询加湿器的水箱水位。"),
    ]
    for q, a in device_queries:
        samples.append(make_sample(q, a))

    # ⭐ 能力范围外的智能家居提问
    smarthome_queries = [
        ("怎么添加新设备", "添加新设备需要在手机APP中进行配网操作。"),
        ("WiFi密码是什么", "这个需要查看您的路由器设置。"),
        ("设备离线了怎么办", "建议检查设备是否通电，并确认WiFi连接正常。"),
        ("怎么重置设备", "通常长按设备重置按钮10秒即可恢复出厂设置。"),
        ("能同时控制几个设备", "我可以同时控制多个设备，您可以直接告诉我需求。"),
    ]
    for q, a in smarthome_queries:
        samples.append(make_sample(q, a))

    return samples


# ═══════════════════════════════════════════════════════
# 8. IMPLICIT — 隐含意图（模糊输入 → 设备控制）
# ═══════════════════════════════════════════════════════
def gen_implicit() -> list:
    """隐含意图：用户没有直接说操作什么设备，但实际是设备控制请求。"""
    samples = []

    # 温度感受 → 开空调（simple）
    temp_feel = [
        ("好冷啊", {"command_type": "simple", "event": "ac_on_heat"}),
        ("太冷了", {"command_type": "simple", "event": "ac_on_heat"}),
        ("有点冷", {"command_type": "simple", "event": "ac_on_heat"}),
        ("好热", {"command_type": "simple", "event": "ac_on_cool"}),
        ("太热了", {"command_type": "simple", "event": "ac_on_cool"}),
        ("好热啊受不了", {"command_type": "simple", "event": "ac_on_cool"}),
        ("有点热", {"command_type": "simple", "event": "ac_on_cool"}),
        ("屋里好闷", {"command_type": "simple", "event": "fan_on"}),
        ("好闷啊", {"command_type": "simple", "event": "fan_on"}),
        ("好干", {"command_type": "simple", "event": "humidifier_on"}),
        ("太干了", {"command_type": "simple", "event": "humidifier_on"}),
        ("好暗啊", {"command_type": "simple", "event": "light_on"}),
        ("太暗了看不清", {"command_type": "simple", "event": "light_on"}),
        ("好亮", {"command_type": "simple", "event": "light_set_brightness", "params": {"brightness": "30"}}),
        ("太亮了", {"command_type": "simple", "event": "light_set_brightness", "params": {"brightness": "30"}}),
    ]
    for user, output in temp_feel:
        samples.append(make_sample(user, json.dumps(output, ensure_ascii=False)))

    # 环境感知 → 条件任务（condition）
    env_implicit = [
        ("外面风好大", {"command_type": "condition", "conditions": [{"sensor": "weather", "value": "windy"}], "actions": [{"event": "curtain_off"}]}),
        ("外面风很大", {"command_type": "condition", "conditions": [{"sensor": "weather", "value": "windy"}], "actions": [{"event": "curtain_off"}]}),
        ("外面下雨了", {"command_type": "condition", "conditions": [{"sensor": "weather", "value": "rain"}], "actions": [{"event": "curtain_off"}]}),
        ("下雨了", {"command_type": "condition", "conditions": [{"sensor": "weather", "value": "rain"}], "actions": [{"event": "curtain_off"}]}),
        ("外面雾好大", {"command_type": "condition", "conditions": [{"sensor": "weather", "value": "fog"}], "actions": [{"event": "purifier_on"}]}),
        ("空气好差", {"command_type": "condition", "conditions": [{"sensor": "air_quality", "operator": ">", "value": 150}], "actions": [{"event": "purifier_on"}]}),
        ("天黑了", {"command_type": "condition", "conditions": [{"sensor": "light", "operator": "<", "value": 200}], "actions": [{"event": "light_on"}]}),
    ]
    for user, output in env_implicit:
        samples.append(make_sample(user, json.dumps(output, ensure_ascii=False)))

    # 场景隐含 → chain（多设备联动）
    scene_implicit = [
        ("我到家了", {"command_type": "chain", "actions": [{"event": "light_on"}, {"event": "ac_on_cool"}]}),
        ("我回来了", {"command_type": "chain", "actions": [{"event": "light_on"}, {"event": "curtain_on"}]}),
        ("我快到家了", {"command_type": "chain", "actions": [{"event": "light_on"}, {"event": "ac_on_cool"}]}),
        ("我要出门了", {"command_type": "chain", "actions": [{"event": "light_off"}, {"event": "ac_off"}, {"event": "tv_off"}]}),
        ("我出门了", {"command_type": "chain", "actions": [{"event": "light_off"}, {"event": "ac_off"}]}),
        ("我要睡觉了", {"command_type": "chain", "actions": [{"event": "light_off"}, {"event": "tv_off"}]}),
        ("准备睡觉", {"command_type": "chain", "actions": [{"event": "light_off"}, {"event": "tv_off"}]}),
        ("晚安", {"command_type": "chain", "actions": [{"event": "light_off"}, {"event": "tv_off"}]}),
        ("我要睡午觉了", {"command_type": "chain", "actions": [{"event": "light_off"}, {"event": "tv_off"}, {"event": "curtain_off"}]}),
        ("看电影", {"command_type": "chain", "actions": [{"event": "light_off"}, {"event": "curtain_off"}, {"event": "tv_on"}]}),
        ("我要看电影", {"command_type": "chain", "actions": [{"event": "light_off"}, {"event": "curtain_off"}, {"event": "tv_on"}]}),
        ("开始学习", {"command_type": "chain", "actions": [{"event": "light_set_brightness", "params": {"brightness": "100"}}, {"event": "speaker_stop"}]}),
    ]
    for user, output in scene_implicit:
        samples.append(make_sample(user, json.dumps(output, ensure_ascii=False)))

    # 延迟特殊表述
    delay_special = [
        ("开灯，10分钟后关掉", {"command_type": "delay", "delay_minutes": 10, "actions": [{"event": "light_off"}]}),
        ("开风扇，半小时后自动关", {"command_type": "delay", "delay_minutes": 30, "actions": [{"event": "fan_off"}]}),
        ("空调开2个小时", {"command_type": "delay", "delay_minutes": 120, "actions": [{"event": "ac_off"}]}),
        ("开灯一个小时后关", {"command_type": "delay", "delay_minutes": 60, "actions": [{"event": "light_off"}]}),
        ("播放音乐，20分钟后停止", {"command_type": "delay", "delay_minutes": 20, "actions": [{"event": "speaker_stop"}]}),
        ("开净化器，45分钟后关", {"command_type": "delay", "delay_minutes": 45, "actions": [{"event": "purifier_off"}]}),
        ("空调开一个半小时", {"command_type": "delay", "delay_minutes": 90, "actions": [{"event": "ac_off"}]}),
        ("帮我开灯，过一会儿关掉", {"command_type": "delay", "delay_minutes": 5, "actions": [{"event": "light_off"}]}),
    ]
    for user, output in delay_special:
        samples.append(make_sample(user, json.dumps(output, ensure_ascii=False)))

    return samples


# ═══════════════════════════════════════════════════════
# 主生成逻辑
# ═══════════════════════════════════════════════════════
def generate_all(target_count=1200):
    print("[1/8] 生成 simple (A类)...")
    simple_a = gen_simple_a()

    print("[2/8] 生成 simple (B类)...")
    simple_b = gen_simple_b()

    print("[3/8] 生成 chain...")
    chain = gen_chain()

    print("[4/8] 生成 timer...")
    timer = gen_timer()

    print("[5/8] 生成 condition...")
    condition = gen_condition()

    print("[6/8] 生成 delay...")
    delay = gen_delay()

    print("[7/8] 生成 cancel + natural_language...")
    cancel = gen_cancel()
    natural = gen_natural_language()

    print("[8/8] 生成 implicit（隐含意图）...")
    implicit = gen_implicit()

    all_data = simple_a + simple_b + chain + timer + condition + delay + cancel + natural + implicit

    # 统计
    from collections import Counter
    ct_dist = Counter()
    nl_count = 0
    for item in all_data:
        content = item["messages"][-1]["content"].strip()
        if content.startswith("{"):
            try:
                obj = json.loads(content)
                ct = obj.get("command_type", "no_ct")
                ct_dist[ct] += 1
            except:
                ct_dist["parse_error"] += 1
        else:
            nl_count += 1

    print(f"\n{'=' * 50}")
    print(f"  数据生成完成: {len(all_data)} 条")
    print(f"{'=' * 50}")
    for ct, cnt in ct_dist.most_common():
        print(f"  {ct:20} {cnt:4}  ({cnt/len(all_data)*100:.1f}%)")
    print(f"  {'natural_language':20} {nl_count:4}  ({nl_count/len(all_data)*100:.1f}%)")
    print(f"{'=' * 50}")

    # 打乱
    random.shuffle(all_data)
    return all_data


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--count", type=int, default=1200, help="目标数据量（实际可能略有偏差）")
    parser.add_argument("--output", type=str, default=None, help="输出文件路径")
    args = parser.parse_args()

    base_dir = os.path.dirname(os.path.abspath(__file__))
    output_path = args.output or os.path.join(base_dir, "mixed_train_data.json")

    print(f"\n[INFO] 目标数据量: ~{args.count} 条")
    print(f"[INFO] 输出路径: {output_path}\n")

    data = generate_all(args.count)

    # 备份旧数据
    if os.path.exists(output_path):
        backup = output_path + ".bak"
        import shutil
        shutil.copy2(output_path, backup)
        print(f"[INFO] 旧数据已备份: {backup}")

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)

    print(f"\n[INFO] 数据已保存: {output_path} ({len(data)} 条)")


if __name__ == "__main__":
    main()
