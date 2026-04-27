# -*- coding: utf-8 -*-
"""
设备别名管理器
==============
三层别名体系：
  1. 自动发现（从 HA /api/states 拉取实体，生成基础别名）
  2. 自定义别名（device_aliases.json 中 custom_aliases 字段，优先级最高）
  3. 自定义实体（不在 HA 中的虚拟设备，脚本模式使用）

核心能力：
  - 别名 → entity_id 反查（用于 HAExecutor 定位实体）
  - entity_id → 别名列表正查（用于生成设备清单注入 prompt）
  - 自动从 HA 拉取实体并生成 discovered 字段
  - 自定义别名和自动发现合并后统一使用

用法：
    from device_manager import DeviceManager
    from ha_client import HAClient

    client = HAClient("http://...", "eyJ...")
    dm = DeviceManager(client)

    # 加载别名（自动发现 + 自定义合并）
    dm.load("device_aliases.json")

    # 反查：别名 → entity_id
    eid = dm.resolve("星星灯")       # → "light.bedroom_star"
    eid = dm.resolve("小夜灯")       # → "light.bedroom_star"（同一实体多别名）

    # 正查：entity_id → 别名列表
    aliases = dm.get_aliases("light.bedroom_star")  # → ["星星灯", "小夜灯"]

    # 获取设备清单（用于注入 prompt）
    device_list = dm.get_device_prompt_text()

    # 自动发现（从 HA 拉取实体）
    dm.auto_discover()

    # 保存 discovered 回文件
    dm.save_discovered("device_aliases.json")
"""

import json
import os
from typing import Optional
from ha_client import HAClient

# 支持自动发现的 HA 域
SUPPORTED_DOMAINS = [
    "light", "climate", "cover", "media_player", "switch",
    "fan", "humidifier", "sensor", "binary_sensor",
    "vacuum", "air_quality", "input_boolean",
]


class DeviceManager:
    """设备别名管理器。

    别名查找优先级：
      custom_aliases > discovered（自动发现）
    """

    def __init__(self, ha_client: HAClient = None):
        """
        Args:
            ha_client: HAClient 实例（可选，传 None 则自动发现不可用）
        """
        self.client = ha_client

        # 合并后的总映射表：alias(小写) → entity_id
        self.alias_to_entity: dict[str, str] = {}

        # 反向映射：entity_id → [aliases]
        self.entity_to_aliases: dict[str, list[str]] = {}

        # 实体元数据：entity_id → {room, domain, friendly_name, ...}
        self.entity_meta: dict[str, dict] = {}

        # 原始配置（用于保存 discovered）
        self._config_path: str | None = None
        self._config_data: dict = {}

    # ═══════════════════════════════════════════
    #  加载与合并
    # ═══════════════════════════════════════════

    def load(self, config_path: str) -> bool:
        """加载 device_aliases.json 并合并所有别名。

        合并顺序：custom_aliases > discovered
        """
        self._config_path = config_path

        if not os.path.isfile(config_path):
            print(f"[DeviceManager] 配置文件不存在: {config_path}（仅使用自定义别名）")
            self._config_data = {"discovered": {}, "custom_aliases": {}, "custom_entities": {}}
        else:
            with open(config_path, "r", encoding="utf-8") as f:
                self._config_data = json.load(f)

        discovered = self._config_data.get("discovered", {})
        custom_aliases = self._config_data.get("custom_aliases", {})
        custom_entities = self._config_data.get("custom_entities", {})

        # 过滤掉 _comment 字段
        custom_aliases = {k: v for k, v in custom_aliases.items() if not k.startswith("_")}
        custom_entities = {k: v for k, v in custom_entities.items() if not k.startswith("_")}
        discovered = {k: v for k, v in discovered.items() if not k.startswith("_")}

        # ── 构建 entity_meta ──
        # 优先用 custom_entities 的元数据，再用 discovered 的
        for eid, meta in custom_entities.items():
            self.entity_meta[eid] = meta
        for eid, meta in discovered.items():
            if eid not in self.entity_meta:
                self.entity_meta[eid] = meta

        # ── 构建 alias → entity 映射（discovered 在前，custom 覆盖）──
        for alias, eid in discovered.items():
            key = alias.lower().strip()
            if key:
                self.alias_to_entity[key] = eid

        # custom_aliases 覆盖 discovered
        for alias, eid in custom_aliases.items():
            key = alias.lower().strip()
            if key:
                self.alias_to_entity[key] = eid

        # 把 entity_id 本身也加入（不区分大小写）
        for eid in self.entity_meta:
            self.alias_to_entity[eid.lower()] = eid

        # ── 构建 entity → aliases 反向映射 ──
        self.entity_to_aliases = {}
        for alias, eid in self.alias_to_entity.items():
            if eid not in self.entity_to_aliases:
                self.entity_to_aliases[eid] = []
            self.entity_to_aliases[eid].append(alias)

        # 去重并排序
        for eid in self.entity_to_aliases:
            seen = set()
            unique = []
            for a in self.entity_to_aliases[eid]:
                if a not in seen:
                    seen.add(a)
                    unique.append(a)
            self.entity_to_aliases[eid] = unique

        count = len(self.alias_to_entity)
        entity_count = len(self.entity_meta)
        print(f"[DeviceManager] 已加载 {entity_count} 个实体, {count} 条别名映射")
        return True

    # ═══════════════════════════════════════════
    #  别名解析
    # ═══════════════════════════════════════════

    def resolve(self, name: str) -> str | None:
        """别名 → entity_id。

        查找流程：
          1. 精确匹配（小写）
          2. 包含匹配（如果别名中包含查询词，或反之）
        """
        if not name:
            return None
        key = name.lower().strip()
        if not key:
            return None

        # 1. 精确匹配
        eid = self.alias_to_entity.get(key)
        if eid:
            return eid

        # 2. 包含匹配（别名包含查询词，如 "客厅主" → "客厅主灯"）
        for alias, eid in self.alias_to_entity.items():
            if key in alias or alias in key:
                return eid

        return None

    def get_aliases(self, entity_id: str) -> list[str]:
        """entity_id → 别名列表。"""
        return self.entity_to_aliases.get(entity_id, [entity_id])

    def get_entity_meta(self, entity_id: str) -> dict | None:
        """获取实体元数据。"""
        return self.entity_meta.get(entity_id)

    def get_domain(self, entity_id: str) -> str | None:
        """获取实体的 domain。"""
        if "." in entity_id:
            return entity_id.split(".")[0]
        meta = self.entity_meta.get(entity_id)
        return meta.get("domain") if meta else None

    def get_room(self, entity_id: str) -> str | None:
        """获取实体所属房间。"""
        meta = self.entity_meta.get(entity_id)
        return meta.get("room") if meta else None

    # ═══════════════════════════════════════════
    #  自动发现
    # ═══════════════════════════════════════════

    def auto_discover(self) -> int:
        """从 HA 自动发现实体并生成别名。

        Returns:
            发现的实体数量
        """
        if self.client is None:
            print("[DeviceManager] 无 HA 客户端，跳过自动发现")
            return 0

        if not self.client.ping():
            print("[DeviceManager] HA 不可达，跳过自动发现")
            return 0

        print("[DeviceManager] 正在从 HA 自动发现实体...")
        states = self.client.get_states()
        if not states:
            print("[DeviceManager] 未获取到实体列表")
            return 0

        discovered = {}
        discovered_meta = {}

        for state in states:
            eid = state.get("entity_id", "")
            attrs = state.get("attributes", {})

            if "." not in eid:
                continue

            domain = eid.split(".")[0]
            if domain not in SUPPORTED_DOMAINS:
                continue

            # 跳过隐藏实体
            hidden = attrs.get("hidden", False)
            if hidden:
                continue

            friendly_name = attrs.get("friendly_name", "")
            area_id = attrs.get("area_id", "")

            # 基础别名：entity_id 本身
            aliases = [eid]

            # friendly_name 作为别名
            if friendly_name:
                aliases.append(friendly_name)

            # 存入 discovered
            for alias in aliases:
                key = alias.lower().strip()
                if key and key not in discovered:
                    discovered[key] = eid

            # 存入 discovered_meta
            discovered_meta[eid] = {
                "domain": domain,
                "friendly_name": friendly_name,
                "area_id": area_id,
            }

        # 合并到 _config_data
        self._config_data["discovered"] = discovered

        # 更新 discovered_meta 到 entity_meta（不覆盖 custom_entities）
        for eid, meta in discovered_meta.items():
            if eid not in self.entity_meta:
                self.entity_meta[eid] = meta

        count = len(discovered)
        print(f"[DeviceManager] 自动发现 {count} 个实体")
        return count

    def save_discovered(self, config_path: str = None):
        """将 discovered 保存回 JSON 文件。"""
        path = config_path or self._config_path
        if not path:
            print("[DeviceManager] 无配置文件路径，跳过保存")
            return

        self._config_data["discovered"] = {
            k: v for k, v in self.alias_to_entity.items()
            # 只保存不是 custom_aliases 的（避免重复）
            if k not in {a.lower() for a in self._config_data.get("custom_aliases", {}) if not a.startswith("_")}
            and k not in {eid.lower() for eid in self._config_data.get("custom_entities", {}) if not eid.startswith("_")}
        }

        with open(path, "w", encoding="utf-8") as f:
            json.dump(self._config_data, f, ensure_ascii=False, indent=2)
        print(f"[DeviceManager] 已保存到 {path}")

    # ═══════════════════════════════════════════
    #  Prompt 设备清单生成
    # ═══════════════════════════════════════════

    def get_device_prompt_text(self) -> str:
        """生成设备清单文本，用于注入 L2 System Prompt。

        格式：按 domain 分组，列出所有别名和 entity_id
        """
        # 按 domain 分组
        domain_groups: dict[str, list[tuple[str, list[str]]]] = {}

        for eid, meta in self.entity_meta.items():
            domain = meta.get("domain", eid.split(".")[0] if "." in eid else "unknown")
            aliases = self.get_aliases(eid)
            friendly = meta.get("friendly_name", "")

            if domain not in domain_groups:
                domain_groups[domain] = []
            domain_groups[domain].append((eid, aliases, friendly))

        if not domain_groups:
            return ""

        # 中文 domain 名
        domain_names = {
            "light": "灯", "climate": "空调/温控", "cover": "窗帘",
            "media_player": "影音设备", "switch": "开关", "fan": "风扇/净化器",
            "humidifier": "加湿器", "vacuum": "扫地机", "sensor": "传感器",
            "binary_sensor": "传感器", "air_quality": "空气质量",
            "input_boolean": "虚拟开关",
        }

        lines = ["可用设备列表（用户可能用别名称呼这些设备）："]
        for domain in sorted(domain_groups.keys()):
            cn_name = domain_names.get(domain, domain)
            lines.append(f"\n【{cn_name}】")
            for eid, aliases, friendly in domain_groups[domain]:
                # 只展示有意义的别名（排除 entity_id 本身和 friendly_name 重复）
                display_aliases = [a for a in aliases
                                   if a != eid and a != friendly and not a.startswith("_")]
                if friendly:
                    display_aliases.insert(0, friendly)

                alias_str = ", ".join(display_aliases) if display_aliases else eid
                room = self.get_room(eid)
                room_str = f" [{room}]" if room else ""
                lines.append(f"  - {alias_str}{room_str}")

        return "\n".join(lines)

    # ═══════════════════════════════════════════
    #  诊断
    # ═══════════════════════════════════════════

    def list_all(self):
        """打印所有设备及其别名。"""
        print("=" * 60)
        print("  设备别名表")
        print("=" * 60)

        for eid, meta in sorted(self.entity_meta.items()):
            aliases = self.get_aliases(eid)
            room = meta.get("room", "?")
            domain = meta.get("domain", "?")
            friendly = meta.get("friendly_name", "")
            alias_str = ", ".join(a for a in aliases if a != eid)

            print(f"\n  {eid}")
            print(f"    名称: {friendly or '-'}")
            print(f"    别名: {alias_str or '-'}")
            print(f"    房间: {room}  域: {domain}")

        print("\n" + "=" * 60)

    def search(self, keyword: str) -> list[tuple[str, str]]:
        """模糊搜索设备。

        Returns:
            [(entity_id, matched_alias), ...]
        """
        results = []
        key = keyword.lower().strip()
        for alias, eid in self.alias_to_entity.items():
            if key in alias:
                results.append((eid, alias))
        return results


def load_device_manager(config_path: str, ha_client: HAClient = None) -> DeviceManager:
    """便捷函数：创建并加载 DeviceManager。

    优先加载 config_path，若文件不存在则尝试加载同目录的 .example.json 作为模板。
    """
    dm = DeviceManager(ha_client)

    # 主配置文件不存在 → 尝试 example 文件作为 fallback
    if not os.path.isfile(config_path):
        example_path = config_path.replace(".json", ".example.json")
        if os.path.isfile(example_path):
            print(f"[DeviceManager] {config_path} 不存在，使用 {example_path} 模板")
            dm.load(example_path)
        else:
            dm.load(config_path)  # 会打印"不存在"警告并使用空数据
    else:
        dm.load(config_path)

    return dm
