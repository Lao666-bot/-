# -*- coding: utf-8 -*-
"""
HA 执行器 — 事件 → Home Assistant API 翻译层
================================================
将 EventBus 的事件翻译为 HA REST API 调用。

翻译流程：
  事件 (event + params)
    → event_registry.json 中的 _ha_services 映射
    → domain + service + entity_id + service_data
    → HAClient.call_service()

设计原则：
  1. event_name → HA 调用的映射完全由 event_registry.json 驱动
  2. room 参数 → 通过 _ha_entities 查找对应 entity_id
  3. params_map 把模型输出的参数名翻译为 HA service 的参数名
  4. _fixed 字段注入固定参数（如 hvac_mode: "cool"）
  5. 不存在的实体/服务会安全跳过并报警

用法：
    from ha_client import HAClient
    from ha_executor import HAExecutor

    client = HAClient("http://192.168.1.100:8123", "eyJ...")
    executor = HAExecutor(client, registry_data)

    # 执行单个事件
    ok = executor.execute("light_on", {"room": "living_room"})
    # → HAClient.call_service("light", "turn_on", entity_id="light.living_room")

    # 批量执行（场景展开后）
    results = executor.execute_batch([
        ("light_on", {"room": "living_room"}),
        ("ac_on_cool", {"room": "bedroom", "temp": "25"}),
    ])
"""

import json
from typing import Optional
from ha_client import HAClient
from device_manager import DeviceManager


class HAExecutor:
    """事件 → HA API 翻译执行器。

    所有映射关系来自 event_registry.json 的 _ha_services 和 _ha_entities 字段。
    设备别名解析通过 DeviceManager 实现，支持一个实体多个别名。
    """

    def __init__(self, client: HAClient, registry_data: dict,
                 device_manager: DeviceManager = None):
        """
        Args:
            client:          HAClient 实例
            registry_data:   event_registry.json 解析后的完整 dict
            device_manager:  DeviceManager 实例（可选，传 None 则不支持 device 参数）
        """
        self.client = client
        self.ha_services = registry_data.get("_ha_services", {})
        self.ha_entities = registry_data.get("_ha_entities", {})
        self.events = registry_data.get("events", {})
        self.global_slots = registry_data.get("global_slots", {})
        self.device_manager = device_manager

    def execute(self, event: str, params: dict) -> dict:
        """执行单个事件，调用对应的 HA service。

        Args:
            event:  事件名（如 light_on, ac_set_temp）
            params: 合并后的完整参数（含 room, temp, brightness 等）

        Returns:
            {"ok": bool, "entity_id": str, "service": str,
             "friendly_name": str, "old_state": str, "new_state": str,
             "detail": str}
        """
        svc_map = self.ha_services.get(event)
        if not svc_map:
            print(f"[HA] 事件 '{event}' 无 HA 服务映射，跳过")
            return False

        domain = svc_map["domain"]
        service = svc_map["service"]
        params_map = svc_map.get("params_map", {})
        fixed_params = svc_map.get("_fixed", {})
        entity_key = svc_map.get("entity_key")  # 用于 tv/speaker 等非 room 类实体
        note = svc_map.get("_note", "")

        # ── 1. 确定 entity_id（device 优先于 room）──
        entity_id = self._resolve_entity_id(event, domain, params, entity_key)
        if entity_id is None:
            return {"ok": False, "entity_id": None, "service": f"{domain}.{service}",
                    "friendly_name": "", "old_state": "", "new_state": "",
                    "detail": "未找到实体"}

        # ── 1.5 查询旧状态（用于反馈） ──
        old_state_obj = self.client.get_state(entity_id)
        old_state = old_state_obj.get("state", "?") if old_state_obj else "?"
        friendly_name = ""
        if old_state_obj:
            friendly_name = old_state_obj.get("attributes", {}).get("friendly_name", entity_id)

        # ── 2. 构建 service_data ──
        service_data = {}

        # 注入固定参数（如 hvac_mode: "cool"）
        service_data.update(fixed_params)

        # 参数翻译：模型参数名 → HA 参数名
        for src_key, dst_key in params_map.items():
            if dst_key == "_fixed":
                continue  # 已在 fixed_params 中处理
            if src_key in params:
                val = params[src_key]
                # 类型转换
                val = self._coerce_value(val, dst_key)
                service_data[dst_key] = val

        # ── 3. 调用 HA API ──
        if note:
            print(f"  [HA] {event} → {domain}.{service}({entity_id}) 备注: {note}")
        else:
            print(f"  [HA] {event} → {domain}.{service}({entity_id})")
        if service_data:
            print(f"       参数: {service_data}")

        svc_result = self.client.call_service(domain, service, entity_id=entity_id, **service_data)

        # ── 3.5 从服务端响应提取结果 ──
        # Mock HA 返回结构化结果 [{"entity_id", "detail", ...}, ...]
        # 标准 HA 返回空列表 []（需要自己查状态）
        server_detail = None
        if isinstance(svc_result, list) and len(svc_result) > 0 and isinstance(svc_result[0], dict):
            if "detail" in svc_result[0]:
                # Mock HA 模式：直接用服务端的反馈
                first = svc_result[0]
                ok = first.get("ok", True)
                server_detail = first.get("detail", "")
                new_state = first.get("new_state", new_state)
                friendly_name = first.get("friendly_name", friendly_name) or friendly_name

        if server_detail:
            # 服务端提供了可读反馈，直接用
            detail = server_detail
            print(f"  [HA OK] {detail}")
        else:
            # 标准 HA 模式：自己查状态生成反馈
            ok = svc_result is not None
            if ok:
                new_state_obj = self.client.get_state(entity_id)
                if new_state_obj:
                    new_state = new_state_obj.get("state", new_state)
                    friendly_name = new_state_obj.get("attributes", {}).get("friendly_name",
                                                                             friendly_name)

            if ok:
                print(f"  [HA OK] {friendly_name} ({entity_id}): {old_state} → {new_state}")
            else:
                print(f"  [HA FAIL] {entity_id} → {service}")

            # 构造人类可读的 detail
            display_name = friendly_name or entity_id
            if ok:
                if service in ("turn_on", "toggle"):
                    detail = f"{display_name} 已打开"
                elif service == "turn_off":
                    detail = f"{display_name} 已关闭"
                elif service_data:
                    param_strs = []
                    for k, v in service_data.items():
                        param_strs.append(f"{k}={v}")
                    detail = f"{display_name} 已设置 {', '.join(param_strs)}"
                else:
                    detail = f"{display_name} → {new_state}"
            else:
                detail = f"{display_name} 操作失败"

        return {"ok": ok, "entity_id": entity_id, "service": f"{domain}.{service}",
                "friendly_name": friendly_name or entity_id, "old_state": old_state,
                "new_state": new_state, "detail": detail}

    def execute_batch(self, actions: list[tuple[str, dict]]) -> dict:
        """批量执行多个事件（场景展开后使用）。

        Args:
            actions: [(event_name, params), ...]

        Returns:
            {"success": int, "failed": int, "results": [execute_result, ...],
             "details": [str, ...]}
        """
        results = []
        details = []
        success = 0
        failed = 0

        for event, params in actions:
            r = self.execute(event, params)
            results.append({"event": event, **r})
            details.append(r["detail"])
            if r["ok"]:
                success += 1
            else:
                failed += 1

        return {
            "success": success,
            "failed": failed,
            "results": results,
        }

    # ═══════════════════════════════════════════
    #  Entity ID 解析
    # ═══════════════════════════════════════════

    def _resolve_entity_id(self, event: str, domain: str,
                           params: dict, entity_key: str = None) -> str | None:
        """根据事件名和参数确定 HA entity_id。

        优先级：
          1. device 参数（用户通过别名指定具体设备）→ DeviceManager 反查
          2. entity_key 存在 → 用特定 key（如 tv → media_player.tv）
          3. room 参数存在 → 查 _ha_entities[domain][room]
          4. domain 下有 "default" → 用默认 entity
          5. 查不到 → 报错返回 None
        """
        room = params.get("room", "all")

        # 1. device 路径（最高优先级 — 别名精确匹配）
        device = params.get("device")
        if device and self.device_manager:
            entity_id = self.device_manager.resolve(device)
            if entity_id:
                print(f"  [DeviceManager] 别名解析: \"{device}\" → {entity_id}")
                return entity_id
            else:
                print(f"  [DeviceManager] 别名未匹配: \"{device}\"")
                # device 匹配失败不 fatal，继续尝试其他路径
                print(f"  [DeviceManager] 回退到 room 路径...")

        # 2. entity_key 路径（tv, robot, purifier 等）
        if entity_key:
            entity_map = self.ha_entities.get(domain, {})
            # 有些 entity_key 对应不同域，如 robot 在 switch 域
            for d, entities in self.ha_entities.items():
                if entity_key in entities:
                    eid = entities[entity_key]
                    return eid
            # 直接用 domain.entity_key
            eid = entity_map.get(entity_key)
            if eid:
                return eid
            print(f"[HA] 实体 '{entity_key}' 在域 '{domain}' 中未找到映射")
            return None

        # 3. room 路径（light, climate, cover, fan, humidifier 等）
        domain_entities = self.ha_entities.get(domain, {})

        if room == "all":
            # room=all → 不指定 entity_id，让 HA 广播到该域所有实体
            return None  # call_service 会不传 entity_id，HA 自动广播

        entity_id = domain_entities.get(room)
        if entity_id:
            return entity_id

        # 4. 有 default 回退
        default_id = domain_entities.get("default")
        if default_id:
            print(f"  [HA] room='{room}' 无映射，使用默认实体: {default_id}")
            return default_id

        print(f"[HA] 域 '{domain}' 的 room='{room}' 无实体映射")
        print(f"       可用: {list(domain_entities.keys())}")
        return None

    # ═══════════════════════════════════════════
    #  参数类型转换
    # ═══════════════════════════════════════════

    def _coerce_value(self, val: str, ha_param: str) -> object:
        """将模型输出的字符串参数转为 HA 期望的类型。

        HA API 参数类型约定：
          - temperature / brightness_pct / volume_level / position → int/float
          - percentage → int (0-100)
          - 其他（hvac_mode, fan_mode, media_content_id 等）→ 保持字符串
        """
        numeric_params = {
            "temperature", "brightness_pct", "volume_level", "position",
            "percentage", "humidity", "rgb_color",
        }

        if ha_param in numeric_params:
            try:
                # 尝试转 float（温度等），否则 int（亮度、百分比）
                if "." in str(val):
                    return float(val)
                return int(val)
            except (ValueError, TypeError):
                return val

        return val

    # ═══════════════════════════════════════════
    #  诊断工具
    # ═══════════════════════════════════════════

    def list_mappings(self):
        """打印所有事件 → HA 的映射关系。"""
        print("=" * 60)
        print("  事件 → HA 映射表")
        print("=" * 60)

        for event_name, svc_map in sorted(self.ha_services.items()):
            domain = svc_map["domain"]
            service = svc_map["service"]
            entity_key = svc_map.get("entity_key", "")
            params_map = svc_map.get("params_map", {})
            note = svc_map.get("_note", "")

            # 找实体
            if entity_key:
                entity_example = f"({entity_key})"
            else:
                room_example = list(self.ha_entities.get(domain, {}).keys())[:2]
                entity_example = f"room→{room_example}" if room_example else "(无映射)"

            print(f"  {event_name:<25} → {domain}.{service:<20} {entity_example}")
            if params_map:
                mapped = {k: v for k, v in params_map.items() if v != "_fixed"}
                if mapped:
                    print(f"    {'':25}   参数映射: {mapped}")
            if note:
                print(f"    {'':25}   备注: {note}")

        print("=" * 60)

    def check_connectivity(self) -> bool:
        """检测 HA 连通性并打印信息。"""
        config = self.client.get_config()
        if config is None:
            print("[HA] 连接失败")
            return False

        print(f"[HA] 已连接: {config.get('location_name', '?')} "
              f"(v{config.get('version', '?')})")
        print(f"     地址: {self.client.url}")
        return True
