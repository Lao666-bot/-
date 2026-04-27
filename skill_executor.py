# -*- coding: utf-8 -*-
r"""
事件驱动的智能家居 Skill 执行引擎 (A+B 混合模式)
==================================================
核心设计：
  A 类（固定参数）：事件名即完整意图，参数全由注册表提供，模型只输出事件名
  B 类（槽位+默认值）：注册表定义参数槽位和默认值，模型可选覆盖

参数填充优先级：模型输出 > 注册表 slots.default > global_slots.default

架构：
  用户输入 → 模型推理 → {"event": "light_on"} 或 {"event": "ac_on_cool", "params": {"temp": "25"}}
                        → EventBus.dispatch()
                        → 参数填充（模型+注册表默认值合并）
                        → invoke 订阅脚本

扩展：
  A 类事件：加 JSON 条目即可，模型只学事件名
  B 类事件：加 JSON 条目 + 定义 slots，模型可选输出参数
  场景事件：scenes 自动展开为子事件
"""

import json
import subprocess
import os
import sys
from pathlib import Path
from typing import Optional, Callable


# ═══════════════════════════════════════════════════════
#  EventBus — 事件总线
# ═══════════════════════════════════════════════════════

class EventBus:
    """轻量事件总线，支持 A/B 两类事件注册与分发。"""

    def __init__(self, dry_run: bool = True):
        self.dry_run = dry_run
        # event_name -> list of subscriber info
        self._subscribers: dict[str, list[dict]] = {}
        # 事件元信息（注册表原始数据）
        self._event_meta: dict[str, dict] = {}
        # 全局槽位（如 room）
        self._global_slots: dict[str, dict] = {}
        # HA 执行器（可选，由 interactive.py 注入）
        self._ha_executor = None

    # ── 注册 ──

    def on(self, event: str, script: str, description: str = "",
           event_type: str = "A", slots: dict = None, inherit_slots: list = None):
        """
        注册一个事件订阅者。

        Args:
            event:         事件名
            script:        订阅者脚本路径
            description:   描述
            event_type:    "A" (固定参数) 或 "B" (槽位+默认值)
            slots:         槽位定义 {"brightness": {"default": "70", "options": [...]}}
            inherit_slots: 继承的全局槽位名列表 ["room"]
        """
        if event not in self._subscribers:
            self._subscribers[event] = []

        meta = {
            "script": script,
            "description": description,
            "type": event_type,
            "slots": slots or {},
            "inherit_slots": inherit_slots or [],
        }
        self._subscribers[event].append(meta)
        self._event_meta[event] = meta

    def on_many(self, mappings: dict, global_slots: dict = None):
        """
        批量注册。mappings 为 event_name -> {script, description, type, slots, inherit_slots}
        """
        if global_slots:
            self._global_slots = global_slots
        for event, info in mappings.items():
            self.on(
                event,
                info.get("script", ""),
                info.get("description", ""),
                info.get("type", "A"),
                info.get("slots", {}),
                info.get("inherit_slots", []),
            )

    def subscribe(self, event: str, callback: Callable):
        """注册一个 Python 回调函数作为订阅者（用于场景展开等）。"""
        if event not in self._subscribers:
            self._subscribers[event] = []
        self._subscribers[event].append({"callback": callback})

    # ── 参数填充 ──

    def _resolve_params(self, event: str, model_params: dict) -> dict:
        """
        合并参数：模型输出 + 注册表默认值。

        优先级：model_params > event.slots.default > global_slots.default

        Args:
            event:        事件名
            model_params: 模型输出的 params（可能为空或部分）

        Returns:
            合并后的完整参数 dict
        """
        meta = self._event_meta.get(event, {})
        merged = {}

        # 1. 先填继承的全局槽位默认值
        for slot_name in meta.get("inherit_slots", []):
            gslot = self._global_slots.get(slot_name, {})
            default = gslot.get("default")
            if default is not None:
                merged[slot_name] = default

        # 2. 再填事件级 slots 默认值（覆盖全局同名的）
        for slot_name, slot_def in meta.get("slots", {}).items():
            default = slot_def.get("default")
            if default is not None:
                merged[slot_name] = default

        # 3. 模型输出覆盖默认值
        for k, v in model_params.items():
            if v is not None:
                merged[k] = str(v)

        # 4. aliases 翻译：将模型输出的中文/别名映射为标准值
        for slot_name, val in list(merged.items()):
            # 先查事件级 slots 的 aliases
            aliases = meta.get("slots", {}).get(slot_name, {}).get("aliases", {})
            if not aliases:
                # 再查全局槽位的 aliases
                aliases = self._global_slots.get(slot_name, {}).get("aliases", {})
            if aliases and val in aliases:
                merged[slot_name] = aliases[val]

        return merged

    # ── 分发 ──

    def dispatch(self, action: dict) -> bool:
        """
        分发一个动作。

        Args:
            action: 模型输出的 JSON，支持：
              - {"event": "light_on"}                          A 类：只用事件名
              - {"event": "ac_on_cool", "params": {...}}      B 类：事件名+可选参数
              - {"events": [...]}                              批量
              - {"event": "scene_home"}                        场景展开
              - {"event": null, "reply": "..."}                拒答
              - {"event": null, "action": "cloud", ...}        上报云端
        """
        # ── 批量事件 ──
        if "events" in action:
            events = action["events"]
            print(f"[批量] {len(events)} 个事件")
            ok = True
            for e in events:
                if not self._dispatch_single(e):
                    ok = False
            return ok

        # ── 云端上报 ──
        if action.get("action") == "cloud":
            reason = action.get("reason", "")
            print(f"[上报云端] {reason}" if reason else "[上报云端] 请求超出本地处理能力")
            return False

        # ── 拒答 ──
        event = action.get("event")
        if event is None or event == "null":
            reply = action.get("reply", "")
            if reply:
                print(f"[回复] {reply}")
            else:
                print("[跳过] 无事件 (event=null)")
            return False

        # ── 单事件（含白名单校验） ──
        return self._dispatch_single(action)

    def _dispatch_single(self, action: dict) -> bool:
        """分发单个事件（含白名单校验 + 参数填充）。"""
        event = action.get("event", "")
        model_params = action.get("params", {}) or {}

        # ── 白名单校验（防止模型瞎编事件） ──
        subscribers = self._subscribers.get(event)
        if not subscribers:
            print(f"[拒绝] 事件 '{event}' 不在注册白名单中，已拦截")
            print(f"        白名单: {sorted(self._subscribers.keys())}")
            return False

        # 参数填充：模型输出 + 注册表默认值
        resolved = self._resolve_params(event, model_params)
        event_type = self._event_meta.get(event, {}).get("type", "A")

        if model_params:
            print(f"[事件] {event} (type={event_type})  模型参数: {model_params}  → 合并后: {resolved}")
        else:
            print(f"[事件] {event} (type={event_type})  使用默认参数: {resolved}")

        # 逐个 invoke 订阅者
        ok = True

        # ── HA 执行模式 ──
        if self._ha_executor is not None and self._ha_client_connected:
            ha_result = self._ha_executor.execute(event, resolved)
            return ha_result  # 返回结构化结果 dict（而非 bool）

        # ── 脚本执行模式（默认）──
        for sub in subscribers:
            if "callback" in sub:
                try:
                    sub["callback"](event, resolved)
                except Exception as e:
                    print(f"[回调异常] {e}")
                    ok = False
            else:
                if not self._invoke_script(sub["script"], event, resolved):
                    ok = False
        return ok

    def _invoke_script(self, script: str, event: str, params: dict) -> bool:
        """
        invoke 订阅者脚本。

        调用格式：./script <event_name> [key=value ...]
        """
        cmd_args = [script, event]
        for k, v in params.items():
            cmd_args.append(f"{k}={v}")
        cmd_str = " ".join(cmd_args)

        if self.dry_run:
            print(f"  [DRY-RUN] {cmd_str}")
            return True

        try:
            result = subprocess.run(
                cmd_args, capture_output=True, text=True, timeout=10,
            )
            if result.returncode == 0:
                print(f"  [OK] {cmd_str}")
                if result.stdout.strip():
                    for line in result.stdout.strip().split("\n"):
                        print(f"       → {line}")
                return True
            else:
                print(f"  [FAIL] {cmd_str}")
                if result.stderr.strip():
                    print(f"         错误: {result.stderr.strip()}")
                return False
        except FileNotFoundError:
            print(f"  [MISSING] 脚本不存在: {script}")
            return False
        except subprocess.TimeoutExpired:
            print(f"  [TIMEOUT] {cmd_str}")
            return False
        except Exception as e:
            print(f"  [ERROR] {cmd_str}: {e}")
            return False

    # ── HA 模式切换 ──

    def set_ha_executor(self, ha_executor, connected: bool = True):
        """设置 HA 执行器。设置后 dispatch 将走 HA API 而非本地脚本。

        Args:
            ha_executor: HAExecutor 实例
            connected:   HA 是否已连通（False 时走 DRY-RUN 逻辑）
        """
        self._ha_executor = ha_executor
        self._ha_client_connected = connected

    def disable_ha(self):
        """禁用 HA 模式，恢复脚本执行。"""
        self._ha_executor = None
        self._ha_client_connected = False

    # ── 白名单校验（公开方法） ──

    def validate_action(self, action: dict) -> tuple[bool, str]:
        """
        预校验模型输出的 action 是否合法，不执行任何副作用。

        Returns:
            (valid: bool, reason: str)
              - valid=True  → 可以安全 dispatch
              - valid=False → 拦截原因说明
        """
        event = action.get("event")

        # event=null / action=cloud / reply → 合法（拒答/上报流程）
        if event is None or event == "null":
            return True, "null_event"
        if action.get("action") == "cloud":
            return True, "cloud_escalation"

        # event 不在白名单
        if event not in self._subscribers:
            return False, f"未注册事件: {event}"

        # params 类型检查（B 类事件）
        params = action.get("params")
        if params is not None and not isinstance(params, dict):
            return False, f"params 类型错误: 期望 dict，收到 {type(params).__name__}"

        return True, "ok"

    # ── 动态注册（运行时） ──

    def register_event(self, event: str, script: str, description: str = "",
                       event_type: str = "A", slots: dict = None,
                       inherit_slots: list = None, save: bool = False) -> bool:
        """运行时动态注册一个新事件。"""
        if event in self._subscribers:
            print(f"[冲突] 事件 '{event}' 已存在")
            return False

        self.on(event, script, description, event_type, slots, inherit_slots)
        print(f"[注册] {event} (type={event_type}) → {script}")
        if description:
            print(f"        描述: {description}")
        if slots:
            print(f"        槽位: {list(slots.keys())}")

        if save:
            self._persist_event(event, {
                "script": script, "description": description,
                "type": event_type, "slots": slots or {},
                "inherit_slots": inherit_slots or [],
            })

        return True

    def register_scene(self, scene: str, sub_events: list[str],
                       description: str = "", save: bool = False) -> bool:
        """运行时动态注册场景事件。"""
        if scene in self._subscribers:
            print(f"[冲突] 场景 '{scene}' 已存在")
            return False

        unregistered = [e for e in sub_events if e not in self._subscribers]
        if unregistered:
            print(f"[警告] 子事件中 {unregistered} 尚未注册")

        self.subscribe(scene, lambda ev, params, subs=sub_events: _expand_scene(self, ev, subs))
        self._event_meta[scene] = {"description": description, "sub_events": sub_events}
        print(f"[注册] 场景 '{scene}' → {len(sub_events)} 个子事件")
        print(f"        子事件: {sub_events}")

        if save:
            self._persist_scene(scene, sub_events)

        return True

    def unregister_event(self, event: str) -> bool:
        """注销一个事件。"""
        if event not in self._subscribers:
            print(f"[未找到] 事件 '{event}' 不存在")
            return False
        del self._subscribers[event]
        self._event_meta.pop(event, None)
        print(f"[注销] 已移除 '{event}'")
        return True

    def _persist_event(self, event: str, info: dict):
        """将新事件追加到 event_registry.json。"""
        registry_path = getattr(self, '_registry_path', 'event_registry.json')
        try:
            path = Path(registry_path)
            data = json.loads(path.read_text("utf-8")) if path.exists() else {"events": {}, "scenes": {}}
            data.setdefault("events", {})[event] = info
            path.write_text(json.dumps(data, ensure_ascii=False, indent=2), "utf-8")
            print(f"[持久化] → {registry_path}")
        except Exception as e:
            print(f"[持久化失败] {e}")

    def _persist_scene(self, scene: str, sub_events: list[str]):
        """将新场景追加到 event_registry.json。"""
        registry_path = getattr(self, '_registry_path', 'event_registry.json')
        try:
            path = Path(registry_path)
            data = json.loads(path.read_text("utf-8")) if path.exists() else {"events": {}, "scenes": {}}
            data.setdefault("scenes", {})[scene] = sub_events
            path.write_text(json.dumps(data, ensure_ascii=False, indent=2), "utf-8")
            print(f"[持久化] → {registry_path}")
        except Exception as e:
            print(f"[持久化失败] {e}")

    # ── 查询 ──

    def list_events(self):
        """打印所有已注册事件。"""
        print("=" * 60)
        print("  已注册事件 (Event Registry)")
        print("=" * 60)
        if not self._subscribers:
            print("  (空)")
            return

        # 分 A 类 / B 类 / 场景
        type_a, type_b, scenes = [], [], []
        for event in sorted(self._subscribers.keys()):
            meta = self._event_meta.get(event, {})
            if "sub_events" in meta:
                scenes.append((event, meta))
            elif meta.get("type") == "B":
                type_b.append((event, meta))
            else:
                type_a.append((event, meta))

        if type_a:
            print(f"\n  ▸ A 类 — 固定参数 (事件名即完整意图)")
            for ev, meta in type_a:
                script = meta.get("script", "?")
                desc = meta.get("description", "")
                exists = "✓" if os.path.isfile(script) else "✗"
                params = self._resolve_params(ev, {})
                print(f"    [{ev}] {exists} {script}")
                if desc:
                    print(f"       {desc}")
                if params:
                    print(f"       默认参数: {params}")

        if type_b:
            print(f"\n  ▸ B 类 — 槽位+默认值 (模型可选覆盖)")
            for ev, meta in type_b:
                script = meta.get("script", "?")
                desc = meta.get("description", "")
                slots = meta.get("slots", {})
                exists = "✓" if os.path.isfile(script) else "✗"
                print(f"    [{ev}] {exists} {script}")
                if desc:
                    print(f"       {desc}")
                if slots:
                    slot_info = {k: f"{v.get('default','?')} (options: {v.get('options',[])})" for k, v in slots.items()}
                    print(f"       槽位: {slot_info}")
                params = self._resolve_params(ev, {})
                if params:
                    print(f"       完整默认参数: {params}")

        if scenes:
            print(f"\n  ▸ 场景事件")
            for ev, meta in scenes:
                subs = meta.get("sub_events", [])
                print(f"    [{ev}] → {subs}")

        print("\n" + "=" * 60)


# ═══════════════════════════════════════════════════════
#  Registry Loader — 从 JSON 加载注册表
# ═══════════════════════════════════════════════════════

def load_registry(bus: EventBus, registry_path: str):
    """
    从 event_registry.json 加载事件注册表。

    JSON 格式：
    {
        "global_slots": {
            "room": {"default": "all", "options": [...], "aliases": {...}}
        },
        "events": {
            "light_on": {"type": "B", "script": "...", "inherit_slots": ["room"], "slots": {}},
            "tv_on":    {"type": "A", "script": "...", "inherit_slots": []}
        },
        "scenes": {
            "scene_home": ["light_on", "ac_on_cool"]
        }
    }
    """
    path = Path(registry_path)
    if not path.exists():
        print(f"[警告] 注册表文件不存在: {registry_path}")
        return

    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)

    # 全局槽位
    global_slots = data.get("global_slots", {})
    bus._global_slots = global_slots

    # 加载事件
    count = 0
    for event_name, info in data.get("events", {}).items():
        bus.on(
            event_name,
            info.get("script", ""),
            info.get("description", ""),
            info.get("type", "A"),
            info.get("slots", {}),
            info.get("inherit_slots", []),
        )
        count += 1

    # 场景展开器
    for scene_name, sub_events in data.get("scenes", {}).items():
        bus.subscribe(scene_name, lambda ev, params, subs=sub_events: _expand_scene(bus, ev, subs))
        bus._event_meta[scene_name] = {"sub_events": sub_events}
        count += 1

    print(f"[注册表] 从 {registry_path} 加载 {count} 条 (A+B 混合模式, {len(global_slots)} 个全局槽位)")

    bus._registry_data = data
    bus._registry_path = registry_path


def _expand_scene(bus: EventBus, scene_name: str, sub_events: list):
    """展开场景事件为多个子事件（每个子事件用各自注册表的默认参数）。"""
    print(f"\n  [场景展开] {scene_name} → {sub_events}")
    for sub_event in sub_events:
        bus.dispatch({"event": sub_event, "params": {}})


# ═══════════════════════════════════════════════════════
#  Stub Generator — 生成示例脚本
# ═══════════════════════════════════════════════════════

def generate_stubs(scripts_dir: str, registry_path: str):
    """根据注册表生成对应的脚本模板。"""
    os.makedirs(scripts_dir, exist_ok=True)

    stub_template = """#!/bin/bash
# {description}
# 事件驱动调用格式：
#   $1 = event_name
#   $2... = key=value 参数
#
# 示例：
#   ./{name} light_on room=living_room
#   ./{name} light_set_brightness room=bedroom brightness=50

EVENT="$1"
shift

for arg in "$@"; do
    key="${{arg%%=*}}"
    val="${{arg#*=}}"
    export "$key=$val"
done

echo "[{name}] 事件: $EVENT | 参数: $*"

case "$EVENT" in
    *)
        echo "  → 执行 $EVENT"
        ;;
esac
"""

    script_events: dict[str, list[str]] = {}
    if os.path.isfile(registry_path):
        with open(registry_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        for event_name, info in data.get("events", {}).items():
            script = info.get("script", "")
            if script:
                script_events.setdefault(script, []).append(event_name)

    for script_path, events in script_events.items():
        stub_file = Path(scripts_dir) / Path(script_path).name
        if not stub_file.exists():
            content = stub_template.format(
                name=stub_file.name,
                description=f"处理事件: {', '.join(events)}",
            )
            stub_file.write_text(content, encoding="utf-8")
            if sys.platform != "win32":
                os.chmod(stub_file, 0o755)
            print(f"[生成] {stub_file} ({len(events)} 个事件)")
        else:
            print(f"[跳过] {stub_file} 已存在")

    print(f"\n[完成] 脚本模板已生成到: {scripts_dir}")
