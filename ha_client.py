# -*- coding: utf-8 -*-
"""
Home Assistant REST API 客户端
================================
纯 HTTP 封装，无第三方依赖（只用了 urllib）。

支持的 API：
  - 调用 service（turn_on / turn_off / set_temperature 等）
  - 查询实体状态
  - 批量查询实体
  - 获取所有实体列表
  - WebSocket 事件订阅（可选）

配置：
  通过 ha_config.json 或环境变量配置：
    HA_URL   = http://192.168.1.100:8123
    HA_TOKEN = eyJ0eXAiOiJKV1QiLCJhbGci...

用法：
    client = HAClient("http://192.168.1.100:8123", "eyJ...")
    # 调用服务
    ok = client.call_service("light", "turn_on", entity_id="light.living_room")
    # 查询状态
    state = client.get_state("light.living_room")
    # 获取实体列表
    entities = client.get_entities()
"""

import json
import os
import urllib.request
import urllib.error
import urllib.parse
from typing import Optional


class HAClient:
    """Home Assistant REST API 客户端。

    HA REST API 文档：https://developers.home-assistant.io/docs/api/rest
    """

    def __init__(self, url: str, token: str, timeout: float = 5.0):
        """
        Args:
            url:     HA 实例地址，如 http://192.168.1.100:8123
            token:   长期访问令牌（Long-Lived Access Token）
            timeout: HTTP 请求超时（秒）
        """
        self.url = url.rstrip("/")
        self.token = token
        self.timeout = timeout

    def _request(self, method: str, path: str, body: dict = None) -> dict | list | None:
        """发送 HTTP 请求到 HA API。

        Returns:
            解析后的 JSON 响应（dict 或 list）
            失败时返回 None 并打印错误
        """
        url = f"{self.url}/api{path}"
        headers = {
            "Authorization": f"Bearer {self.token}",
            "Content-Type": "application/json",
        }

        data = json.dumps(body).encode("utf-8") if body else None
        req = urllib.request.Request(url, data=data, headers=headers, method=method)

        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                content = resp.read().decode("utf-8")
                if content:
                    return json.loads(content)
                return None
        except urllib.error.HTTPError as e:
            error_body = e.read().decode("utf-8", errors="replace") if e.fp else ""
            print(f"[HA HTTP {e.code}] {error_body}")
            return None
        except urllib.error.URLError as e:
            print(f"[HA 连接失败] {e.reason}")
            return None
        except Exception as e:
            print(f"[HA 请求异常] {e}")
            return None

    # ═══════════════════════════════════════════
    #  核心 API
    # ═══════════════════════════════════════════

    def call_service(self, domain: str, service: str,
                     entity_id: str = None, **kwargs) -> dict | list | None:
        """调用 HA service。

        Args:
            domain:    设备域（light / climate / cover / media_player / switch / fan 等）
            service:   服务名（turn_on / turn_off / set_temperature 等）
            entity_id: 实体 ID（如 light.living_room）
            **kwargs:  额外参数（如 temperature=26, brightness_pct=70）

        Returns:
            服务端返回的响应（dict/list）。
            - 标准 HA: 返回空列表 []（成功）
            - Mock HA: 返回结构化结果 [{"entity_id", "friendly_name", "ok", "detail"}, ...]
            - 失败: None
        """
        path = f"/services/{domain}/{service}"
        body = {}
        if entity_id:
            body["entity_id"] = entity_id
        body.update(kwargs)

        result = self._request("POST", path, body)
        return result

    def get_state(self, entity_id: str) -> dict | None:
        """查询单个实体的状态。

        Returns:
            {
                "entity_id": "light.living_room",
                "state": "on",
                "attributes": {"brightness": 255, "friendly_name": "客厅灯"},
                "last_changed": "...",
                "last_updated": "..."
            }
        """
        path = f"/states/{entity_id}"
        return self._request("GET", path)

    def get_states(self) -> list:
        """查询所有实体状态。"""
        return self._request("GET", "/states") or []

    def get_entities(self, domain: str = None) -> list:
        """获取实体列表（带属性）。

        Args:
            domain: 可选，只返回指定域的实体

        Returns:
            [{"entity_id": "light.living_room", "attributes": {...}}, ...]
        """
        path = f"/entities"
        if domain:
            path += f"?filter=domain={domain}"
        return self._request("GET", path) or []

    # ═══════════════════════════════════════════
    #  便捷方法
    # ═══════════════════════════════════════════

    def turn_on(self, entity_id: str, **params) -> bool:
        """打开实体（通用）。"""
        domain = entity_id.split(".")[0]
        return self.call_service(domain, "turn_on", entity_id=entity_id, **params)

    def turn_off(self, entity_id: str) -> bool:
        """关闭实体（通用）。"""
        domain = entity_id.split(".")[0]
        return self.call_service(domain, "turn_off", entity_id=entity_id)

    def toggle(self, entity_id: str) -> bool:
        """切换实体状态。"""
        domain = entity_id.split(".")[0]
        return self.call_service(domain, "toggle", entity_id=entity_id)

    # ═══════════════════════════════════════════
    #  连通性检测
    # ═══════════════════════════════════════════

    def ping(self) -> bool:
        """检测 HA 连通性。GET /api/ 应返回 API 信息。"""
        result = self._request("GET", "/")
        return result is not None

    def get_config(self) -> dict | None:
        """获取 HA 配置信息（版本、位置等）。"""
        return self._request("GET", "/config")


# ═══════════════════════════════════════════════════════
#  配置加载
# ═══════════════════════════════════════════════════════

CONFIG_PATHS = [
    "ha_config.json",                                          # 项目根目录
    os.path.expanduser("~/.config/smart_home/ha_config.json"), # 用户配置目录
]


def load_config(config_path: str = None) -> dict | None:
    """加载 HA 配置文件。

    配置文件格式（ha_config.json）：
    {
        "url": "http://192.168.1.100:8123",
        "token": "eyJ0eXAiOiJKV1QiLCJhbGci...",
        "timeout": 5
    }

    也支持环境变量：HA_URL, HA_TOKEN
    环境变量优先于配置文件。
    """
    if config_path is None:
        for p in CONFIG_PATHS:
            if os.path.isfile(p):
                config_path = p
                break

    config = {}
    if config_path and os.path.isfile(config_path):
        with open(config_path, "r", encoding="utf-8") as f:
            config = json.load(f)

    # 环境变量覆盖
    config["url"] = os.environ.get("HA_URL", config.get("url", ""))
    config["token"] = os.environ.get("HA_TOKEN", config.get("token", ""))
    config["timeout"] = float(os.environ.get("HA_TIMEOUT", config.get("timeout", 5)))

    if not config.get("url") or not config.get("token"):
        return None

    return config


def create_client(config_path: str = None) -> HAClient | None:
    """从配置文件/环境变量创建 HA 客户端。失败返回 None。"""
    config = load_config(config_path)
    if config is None:
        return None
    return HAClient(config["url"], config["token"], config.get("timeout", 5))
