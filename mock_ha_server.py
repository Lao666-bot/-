# -*- coding: utf-8 -*-
"""
Mock Home Assistant API Server
==============================
模拟 HA REST API，提供虚拟设备用于测试，无需安装真实 HA。

支持的虚拟设备（参考 device_aliases.example.json）：
  - 灯光：light.living_room_main, light.living_room_strip, light.living_room_ambient,
          light.bedroom_main, light.bedroom_star, light.study
  - 空调：climate.living_room, climate.bedroom
  - 窗帘：cover.living_room, cover.bedroom
  - 风扇：fan.living_room
  - 电视：media_player.tv, media_player.projector
  - 音箱：media_player.speaker
  - 净化器：switch.purifier
  - 加湿器：humidifier.living_room
  - 扫地机器人：vacuum.robot
  - 新风系统：fan.fresh_air

用法：
    conda activate llm_micro
    python mock_ha_server.py

启动后：
    1. 创建 ha_config.json（脚本会自动提示）
    2. 用 interactive.py --ha 连接测试
"""

import json
import os
import sys
import threading
import time
from http.server import HTTPServer, BaseHTTPRequestHandler
from urllib.parse import urlparse

if sys.platform == "win32":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

# ── 配置 ──
HOST = "127.0.0.1"
PORT = 8123

# ── 模拟长-lived access token ──
MOCK_TOKEN = "eyJ0eXAiOiJKV1QiLCJhbGciOiJIUzI1NiJ9.mock_token_for_testing_only"

# ── 虚拟设备状态 ──
# 所有设备的状态存储在这里，服务调用会修改这些状态
device_states = {}

# ── 设备定义（domain.entity_id → 默认状态）──
VIRTUAL_DEVICES = {
    # 灯光
    "light.living_room_main": {
        "friendly_name": "客厅主灯",
        "domain": "light",
        "room": "living_room",
        "state": "off",
        "attributes": {"brightness": 255, "color_mode": "brightness", "supported_color_modes": ["brightness", "color_temp"]},
    },
    "light.living_room_strip": {
        "friendly_name": "灯带",
        "domain": "light",
        "room": "living_room",
        "state": "off",
        "attributes": {"brightness": 128, "color_mode": "hs_color", "hs_color": [0, 100], "rgb_color": [255, 0, 0]},
    },
    "light.living_room_ambient": {
        "friendly_name": "氛围灯",
        "domain": "light",
        "room": "living_room",
        "state": "off",
        "attributes": {"brightness": 80, "color_mode": "color_temp", "color_temp": 400},
    },
    "light.bedroom_main": {
        "friendly_name": "卧室主灯",
        "domain": "light",
        "room": "bedroom",
        "state": "off",
        "attributes": {"brightness": 200, "color_mode": "brightness", "supported_color_modes": ["brightness"]},
    },
    "light.bedroom_star": {
        "friendly_name": "星星灯",
        "domain": "light",
        "room": "bedroom",
        "state": "off",
        "attributes": {"brightness": 60, "color_mode": "color_temp", "color_temp": 500},
    },
    "light.study": {
        "friendly_name": "书房灯",
        "domain": "light",
        "room": "study",
        "state": "off",
        "attributes": {"brightness": 200, "color_mode": "brightness"},
    },
    "light.hallway": {
        "friendly_name": "走廊灯",
        "domain": "light",
        "room": "hallway",
        "state": "off",
        "attributes": {"brightness": 128},
    },
    # 空调
    "climate.living_room": {
        "friendly_name": "客厅空调",
        "domain": "climate",
        "room": "living_room",
        "state": "off",
        "attributes": {"temperature": 26, "hvac_mode": "off", "fan_mode": "auto"},
    },
    "climate.bedroom": {
        "friendly_name": "卧室空调",
        "domain": "climate",
        "room": "bedroom",
        "state": "off",
        "attributes": {"temperature": 24, "hvac_mode": "off", "fan_mode": "auto"},
    },
    # 窗帘
    "cover.living_room": {
        "friendly_name": "客厅窗帘",
        "domain": "cover",
        "room": "living_room",
        "state": "open",
        "attributes": {"current_position": 100},
    },
    "cover.bedroom": {
        "friendly_name": "卧室窗帘",
        "domain": "cover",
        "room": "bedroom",
        "state": "closed",
        "attributes": {"current_position": 0},
    },
    # 风扇
    "fan.living_room": {
        "friendly_name": "客厅风扇",
        "domain": "fan",
        "room": "living_room",
        "state": "off",
        "attributes": {"percentage": 0, "speed": "off"},
    },
    "fan.fresh_air": {
        "friendly_name": "新风系统",
        "domain": "fan",
        "room": "all",
        "state": "off",
        "attributes": {"percentage": 0},
    },
    # 电视 / 投影仪
    "media_player.tv": {
        "friendly_name": "电视",
        "domain": "media_player",
        "room": "living_room",
        "state": "off",
        "attributes": {"source_list": ["HDMI1", "HDMI2", "AV"], "volume_level": 0.3},
    },
    "media_player.projector": {
        "friendly_name": "投影仪",
        "domain": "media_player",
        "room": "living_room",
        "state": "off",
        "attributes": {"source": "HDMI1", "volume_level": 0.5},
    },
    # 音箱
    "media_player.speaker": {
        "friendly_name": "音箱",
        "domain": "media_player",
        "room": "living_room",
        "state": "off",
        "attributes": {"volume_level": 0.3, "source": "Bluetooth"},
    },
    # 净化器
    "switch.purifier": {
        "friendly_name": "空气净化器",
        "domain": "switch",
        "room": "living_room",
        "state": "off",
        "attributes": {},
    },
    # 加湿器
    "humidifier.living_room": {
        "friendly_name": "加湿器",
        "domain": "humidifier",
        "room": "living_room",
        "state": "off",
        "attributes": {"humidity": 50, "mode": "auto"},
    },
    # 扫地机器人
    "vacuum.robot": {
        "friendly_name": "扫地机器人",
        "domain": "vacuum",
        "room": "all",
        "state": "docked",
        "attributes": {"battery_level": 100},
    },
}

# 初始化设备状态
for eid, dev in VIRTUAL_DEVICES.items():
    device_states[eid] = {
        "entity_id": eid,
        "state": dev["state"],
        "attributes": dict(dev["attributes"]),
        "friendly_name": dev["friendly_name"],
    }


def _log(msg):
    print(f"  [MockHA] {msg}")


# ── 服务调用处理 ──
def handle_service_call(domain, service, data):
    """处理 HA /api/services/<domain>/<service> 调用"""
    entity_id = data.get("entity_id")
    # 兼容两种格式：平铺 {"brightness": 80} 或嵌套 {"service_data": {"brightness": 80}}
    service_data = data.get("service_data", {})
    if not service_data:
        # 平铺格式：去掉 entity_id 后的剩余字段就是 service_data
        service_data = {k: v for k, v in data.items() if k != "entity_id"}

    if entity_id:
        targets = [entity_id]
    else:
        # 没指定 entity_id → 广播到该 domain 所有设备
        targets = [eid for eid in device_states if eid.startswith(f"{domain}.")]

    changed = []
    results = []  # 每个实体的执行结果
    for eid in targets:
        if eid not in device_states:
            _log(f"  WARN: 未知实体 {eid}")
            results.append({"entity_id": eid, "ok": False, "detail": f"未知实体 {eid}"})
            continue

        state = device_states[eid]
        old_state = state["state"]
        friendly_name = state["friendly_name"]

        # 根据域名和服务更新状态
        if domain == "light":
            if service in ("turn_on", "toggle"):
                state["state"] = "on"
                if "brightness_pct" in service_data:
                    state["attributes"]["brightness"] = int(float(service_data["brightness_pct"]) * 2.55)
                elif "brightness" in service_data:
                    state["attributes"]["brightness"] = int(service_data["brightness"])
            elif service == "turn_off":
                state["state"] = "off"
            elif service == "set_color" and state["state"] == "on":
                color = service_data.get("color", "warm_white")
                color_map = {
                    "red": [255, 0, 0], "green": [0, 255, 0], "blue": [0, 0, 255],
                    "warm_white": [255, 214, 170], "cool_white": [200, 220, 255],
                    "white": [255, 255, 255], "purple": [128, 0, 255],
                }
                if color in color_map:
                    state["attributes"]["rgb_color"] = color_map[color]
                state["attributes"]["color_mode"] = "hs_color"
            elif service == "set_color_temp" and state["state"] == "on":
                temp = service_data.get("color_temp", 400)
                state["attributes"]["color_temp"] = int(temp)

        elif domain == "climate":
            if service in ("turn_on", "set_hvac_mode"):
                state["state"] = "on"
                mode = service_data.get("hvac_mode", service_data.get("mode", "cool"))
                state["attributes"]["hvac_mode"] = mode
            elif service == "turn_off":
                state["state"] = "off"
            elif service == "set_temperature":
                temp = service_data.get("temperature", service_data.get("value", 26))
                state["attributes"]["temperature"] = float(temp)
                # 设温度时自动开启
                if state["state"] == "off":
                    state["state"] = "on"
                    state["attributes"]["hvac_mode"] = service_data.get("hvac_mode", "cool")
            elif service == "set_fan_mode":
                state["attributes"]["fan_mode"] = service_data.get("fan_mode", "auto")

        elif domain == "cover":
            if service == "open":
                state["state"] = "open"
                state["attributes"]["current_position"] = 100
            elif service == "close":
                state["state"] = "closed"
                state["attributes"]["current_position"] = 0
            elif service == "set_position":
                pos = int(service_data.get("position", 50))
                state["attributes"]["current_position"] = pos
                state["state"] = "open" if pos > 0 else "closed"

        elif domain == "fan":
            if service == "turn_on":
                state["state"] = "on"
                state["attributes"]["percentage"] = 50
            elif service == "turn_off":
                state["state"] = "off"
                state["attributes"]["percentage"] = 0
            elif service == "set_percentage":
                pct = int(service_data.get("percentage", 50))
                state["attributes"]["percentage"] = pct
                state["state"] = "on" if pct > 0 else "off"
            elif service == "set_speed":
                speed = service_data.get("speed", "medium")
                speed_pct = {"low": 25, "medium": 50, "high": 100}
                state["attributes"]["percentage"] = speed_pct.get(speed, 50)
                state["state"] = "on"

        elif domain == "media_player":
            if service in ("turn_on", "media_play"):
                state["state"] = "on" if service == "turn_on" else "playing"
            elif service in ("turn_off", "media_pause"):
                state["state"] = "off" if service == "turn_off" else "idle"
            elif service == "volume_set":
                vol = float(service_data.get("volume_level", 0.3))
                state["attributes"]["volume_level"] = vol

        elif domain == "switch":
            if service == "turn_on":
                state["state"] = "on"
            elif service == "turn_off":
                state["state"] = "off"

        elif domain == "humidifier":
            if service == "turn_on":
                state["state"] = "on"
            elif service == "turn_off":
                state["state"] = "off"
            elif service == "set_humidity":
                state["attributes"]["humidity"] = int(service_data.get("humidity", 50))

        elif domain == "vacuum":
            if service == "start":
                state["state"] = "cleaning"
            elif service == "return_to_base":
                state["state"] = "returning"
            elif service in ("turn_on", "turn_off"):
                state["state"] = "docked" if service == "turn_off" else "cleaning"

        new_state = state["state"]
        if old_state != new_state or service_data:
            changed.append(eid)

        # 生成可读反馈
        display = friendly_name or eid
        param_parts = []
        if domain == "light" and service in ("turn_on", "toggle") and "brightness" in service_data:
            param_parts.append(f"亮度={service_data['brightness']}")
        if domain == "light" and service == "set_color" and "color" in service_data:
            param_parts.append(f"颜色={service_data['color']}")
        if domain == "light" and service == "set_color_temp" and "color_temp" in service_data:
            param_parts.append(f"色温={service_data['color_temp']}")
        if domain == "climate" and "temperature" in service_data:
            param_parts.append(f"温度={service_data['temperature']}°C")
        if domain == "climate" and service == "set_fan_mode" and "fan_mode" in service_data:
            param_parts.append(f"风速={service_data['fan_mode']}")
        if domain == "cover" and service == "set_position" and "position" in service_data:
            param_parts.append(f"开合度={service_data['position']}%")
        if domain == "fan" and service == "set_percentage" and "percentage" in service_data:
            param_parts.append(f"风速={service_data['percentage']}%")
        if domain == "fan" and service == "set_speed" and "speed" in service_data:
            param_parts.append(f"档位={service_data['speed']}")
        if domain == "media_player" and service == "volume_set" and "volume_level" in service_data:
            param_parts.append(f"音量={int(service_data['volume_level']*100)}%")
        if domain == "humidifier" and service == "set_humidity" and "humidity" in service_data:
            param_parts.append(f"湿度={service_data['humidity']}%")

        if service in ("turn_on", "toggle", "open", "start", "media_play"):
            detail = f"{display} 已打开"
            if param_parts:
                detail += f"，{', '.join(param_parts)}"
        elif service in ("turn_off", "close", "return_to_base", "media_pause"):
            detail = f"{display} 已关闭"
        elif param_parts:
            detail = f"{display} 已设置 {', '.join(param_parts)}"
        else:
            detail = f"{display} → {new_state}"

        _log(f"  {domain}.{service} → {eid}: {old_state} → {new_state}")
        results.append({
            "entity_id": eid,
            "friendly_name": friendly_name,
            "ok": True,
            "old_state": old_state,
            "new_state": new_state,
            "detail": detail,
        })

    return results


class MockHAHandler(BaseHTTPRequestHandler):
    """模拟 HA REST API"""

    def log_message(self, format, *args):
        # 抑制默认的请求日志
        pass

    def _send_json(self, data, status=200):
        body = json.dumps(data, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", len(body))
        self.end_headers()
        self.wfile.write(body)

    def _check_auth(self):
        auth = self.headers.get("Authorization", "")
        if auth != f"Bearer {MOCK_TOKEN}":
            self._send_json({"message": "Unauthorized"}, 401)
            return False
        return True

    def do_GET(self):
        path = urlparse(self.path).path

        if path == "/api/":
            self._send_json({"message": "API running"})
            return

        if path == "/api/states":
            if not self._check_auth():
                return
            # 返回所有设备状态（设备自动发现用这个）
            states = []
            for eid, state in device_states.items():
                states.append({
                    "entity_id": eid,
                    "state": state["state"],
                    "attributes": {
                        "friendly_name": state["friendly_name"],
                        **state["attributes"],
                    },
                    "last_changed": time.strftime("%Y-%m-%dT%H:%M:%S.000Z"),
                    "last_updated": time.strftime("%Y-%m-%dT%H:%M:%S.000Z"),
                })
            self._send_json(states)
            return

        # /api/states/<entity_id>
        if path.startswith("/api/states/light.") or path.startswith("/api/states/"):
            if not self._check_auth():
                return
            eid = path.replace("/api/states/", "")
            if eid in device_states:
                s = device_states[eid]
                self._send_json({
                    "entity_id": eid,
                    "state": s["state"],
                    "attributes": {"friendly_name": s["friendly_name"], **s["attributes"]},
                    "last_changed": time.strftime("%Y-%m-%dT%H:%M:%S.000Z"),
                    "last_updated": time.strftime("%Y-%m-%dT%H:%M:%S.000Z"),
                })
            else:
                self._send_json({"message": f"Entity {eid} not found"}, 404)
            return

        self._send_json({"message": "Not found"}, 404)

    def do_POST(self):
        path = urlparse(self.path).path

        # /api/services/<domain>/<service>
        if path.startswith("/api/services/"):
            if not self._check_auth():
                return
            parts = path.split("/")
            if len(parts) >= 5:
                domain = parts[3]
                service = parts[4]
                content_len = int(self.headers.get("Content-Length", 0))
                body = json.loads(self.rfile.read(content_len)) if content_len > 0 else {}
                results = handle_service_call(domain, service, body)
                # 返回结构化结果（而非空数组），让客户端可以展示反馈
                self._send_json(results)
                return

        self._send_json({"message": "Not found"}, 404)


def generate_ha_config(config_path, url, token):
    """生成 ha_config.json"""
    config = {
        "ha_url": url,
        "ha_token": token,
    }
    with open(config_path, "w", encoding="utf-8") as f:
        json.dump(config, f, ensure_ascii=False, indent=2)
    print(f"  [OK] 配置已写入: {config_path}")


def main():
    base_dir = os.path.dirname(os.path.abspath(__file__))

    print("=" * 55)
    print("  Mock Home Assistant Server")
    print("  模拟 HA REST API，提供虚拟设备用于测试")
    print("=" * 55)

    ha_url = f"http://{HOST}:{PORT}"
    print(f"\n  API 地址: {ha_url}")
    print(f"  Token:    {MOCK_TOKEN}")
    print(f"\n  虚拟设备 ({len(VIRTUAL_DEVICES)} 个):")

    by_room = {}
    for eid, dev in VIRTUAL_DEVICES.items():
        room = dev["room"]
        by_room.setdefault(room, []).append((eid, dev["friendly_name"]))

    for room, devs in sorted(by_room.items()):
        print(f"    [{room}]")
        for eid, name in devs:
            print(f"      {eid:<40} {name}")

    # 自动生成 ha_config.json
    config_path = os.path.join(base_dir, "ha_config.json")
    if not os.path.exists(config_path):
        print(f"\n  自动生成 ha_config.json ...")
        generate_ha_config(config_path, ha_url, MOCK_TOKEN)
    else:
        print(f"\n  ha_config.json 已存在，跳过生成")

    print(f"\n  启动服务器 ({HOST}:{PORT}) ...")
    print(f"  按 Ctrl+C 停止\n")

    server = HTTPServer((HOST, PORT), MockHAHandler)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n  服务器已停止")
        server.server_close()


if __name__ == "__main__":
    main()
