# -*- coding: utf-8 -*-
"""
L2.5 调度引擎 — 复杂指令执行层
================================
接收 L2 0.8B 输出的结构化 JSON，根据 command_type 分发到对应的子系统：
  - simple:    直接执行（单设备即时控制，与现有 EventBus.dispatch() 相同）
  - chain:     连锁动作（多设备同时/顺序执行）
  - timer:     定时任务（注册到 Timer 子系统，到达指定时间后执行）
  - condition: 条件任务（注册到 Rule 引擎，持续监控传感器条件触发）
  - delay:     延时任务（注册到 Delay 队列，倒计时结束后执行）
  - cancel:    取消/修改已注册的定时/条件/延时任务

设计原则：
  - 0.8B 只负责"理解用户意图 → 输出结构化 JSON"
  - L2.5 负责将结构化 JSON 转化为实际的调度和执行
  - 时间管理、条件监控、延时队列由代码逻辑处理，不依赖模型记忆

JSON 输出格式（由 L2 0.8B 生成）：
  单设备即时控制（type=simple）:
    {"command_type": "simple", "event": "light_on", "params": {"room": "living_room"}}

  连锁动作（type=chain）:
    {"command_type": "chain", "actions": [
      {"event": "light_on"}, {"event": "ac_on_cool", "params": {"temp": "26"}}, {"event": "curtain_on"}
    ]}

  定时任务（type=timer）:
    {"command_type": "timer", "trigger_time": "每天 18:00",
     "repeat": "daily",
     "actions": [{"event": "light_on"}]}
    {"command_type": "timer", "trigger_time": "周一到周五 08:00",
     "repeat": "weekday",
     "actions": [{"event": "ac_on_cool"}]}

  条件任务（type=condition）:
    {"command_type": "condition", "conditions": [{"sensor": "temperature", "operator": ">", "value": 30}],
     "actions": [{"event": "ac_on_cool"}]}
    {"command_type": "condition", "conditions": [
       {"type": "time", "value": "18:00-22:00"},
       {"sensor": "weather", "value": "rain"}
     ], "actions": [{"event": "curtain_off"}]}

  延时任务（type=delay）:
    {"command_type": "delay", "delay_minutes": 10, "actions": [{"event": "light_off"}]}

  取消任务（type=cancel）:
    {"command_type": "cancel", "target": "最近的定时任务"}  或
    {"command_type": "cancel", "target_id": "timer_001"}
"""

import json
import time
import threading
import re
from datetime import datetime, timedelta
from typing import Optional


# ═══════════════════════════════════════════════════════
#  CommandParser — 解析 L2 输出的结构化 JSON
# ═══════════════════════════════════════════════════════

class CommandParser:
    """解析 L2 输出的 JSON，统一为内部 Command 对象。"""

    @staticmethod
    def parse(raw_output: str) -> Optional[dict]:
        """
        从 L2 的原始输出中解析出结构化指令。

        支持：
        1. 完整 JSON（包含 command_type）
        2. 旧格式 JSON（只有 event，兼容现有逻辑）
        3. 非结构化自然语言（返回 None，由上层处理为对话）

        Returns:
            解析后的 command dict，或 None（自然语言回复）
        """
        action = CommandParser._extract_json(raw_output)
        if action is None:
            return None

        # 旧格式兼容：只有 event 字段，没有 command_type
        if "command_type" not in action and "event" in action:
            action["command_type"] = "simple"

        # 校验 command_type
        valid_types = {"simple", "chain", "timer", "condition", "delay", "cancel"}
        cmd_type = action.get("command_type", "")
        if cmd_type not in valid_types:
            # 无效类型，降级为 simple
            action["command_type"] = "simple"

        return action

    @staticmethod
    def _extract_json(text: str) -> Optional[dict]:
        """从文本中提取 JSON（容错，支持嵌套结构）。

        优先级：
        1. 整段文本本身就是 JSON
        2. Markdown code block 中的 JSON
        3. 第一个完整的 {...}（平衡括号匹配，支持嵌套）
        """
        # 1. 直接尝试解析整段
        try:
            return json.loads(text.strip())
        except (json.JSONDecodeError, TypeError):
            pass

        # 2. 尝试从 markdown code block 中提取
        md_match = re.search(r'```(?:json)?\s*(\{.*?\})\s*```', text, re.DOTALL)
        if md_match:
            try:
                return json.loads(md_match.group(1))
            except json.JSONDecodeError:
                pass

        # 3. 平衡括号匹配：找到第一个 { 及其对应的 }
        #    用栈计数来处理嵌套的 { "actions": [...] } 等结构
        start = text.find('{')
        if start == -1:
            return None

        depth = 0
        for i in range(start, len(text)):
            if text[i] == '{':
                depth += 1
            elif text[i] == '}':
                depth -= 1
                if depth == 0:
                    candidate = text[start:i + 1]
                    try:
                        return json.loads(candidate)
                    except json.JSONDecodeError:
                        # 平衡括号匹配到了但不是合法 JSON，放弃
                        break

        return None


# ═══════════════════════════════════════════════════════
#  Scheduler — 统一调度入口
# ═══════════════════════════════════════════════════════

class Scheduler:
    """L2.5 调度引擎，根据 command_type 分发到各子系统。"""

    def __init__(self, event_bus):
        """
        Args:
            event_bus: EventBus 实例（用于执行具体事件）
        """
        self.bus = event_bus
        self.timer_engine = TimerEngine()
        self.rule_engine = RuleEngine()
        self.delay_engine = DelayEngine()
        self._task_counter = 0

    def dispatch(self, command: dict) -> dict:
        """
        调度一个结构化指令。

        Args:
            command: 由 CommandParser.parse() 输出的结构化 dict

        Returns:
            {"success": bool, "message": str, "task_id": str|None}
        """
        cmd_type = command.get("command_type", "simple")

        if cmd_type == "simple":
            return self._dispatch_simple(command)
        elif cmd_type == "chain":
            return self._dispatch_chain(command)
        elif cmd_type == "timer":
            return self._dispatch_timer(command)
        elif cmd_type == "condition":
            return self._dispatch_condition(command)
        elif cmd_type == "delay":
            return self._dispatch_delay(command)
        elif cmd_type == "cancel":
            return self._dispatch_cancel(command)
        else:
            return {"success": False, "message": f"未知指令类型: {cmd_type}", "task_id": None}

    # ── Simple: 单设备即时控制 ──

    def _dispatch_simple(self, command: dict) -> dict:
        """直接执行单个事件（兼容现有 EventBus.dispatch）。"""
        event = command.get("event")
        params = command.get("params", {})
        action = {"event": event, "params": params}

        valid, reason = self.bus.validate_action(action)
        if not valid:
            return {"success": False, "message": f"白名单拦截: {reason}", "task_id": None}

        result = self.bus.dispatch(action)

        # 如果 HA 返回了结构化结果，提取 detail 作为反馈
        if isinstance(result, dict) and "detail" in result:
            msg = result["detail"] if result["ok"] else f"执行失败: {result.get('detail', '')}"
            return {"success": result["ok"], "message": msg, "task_id": None,
                    "ha_result": result}

        # 脚本/DRY-RUN 模式：返回简单结果
        return {"success": bool(result), "message": f"执行: {event}", "task_id": None}

    # ── Chain: 连锁动作 ──

    def _dispatch_chain(self, command: dict) -> dict:
        """顺序执行多个事件。"""
        actions = command.get("actions", [])
        if not actions:
            return {"success": False, "message": "连锁动作列表为空", "task_id": None}

        print(f"[Chain] 执行 {len(actions)} 个连锁动作")
        results = []
        details = []
        for i, act in enumerate(actions):
            event = act.get("event", "")
            params = act.get("params", {})
            action = {"event": event, "params": params}

            valid, reason = self.bus.validate_action(action)
            if not valid:
                results.append({"event": event, "success": False, "reason": reason})
                details.append(f"{event}: 拦截 - {reason}")
                print(f"  [{i+1}/{len(actions)}] {event} → 拦截: {reason}")
                continue

            result = self.bus.dispatch(action)
            if isinstance(result, dict) and "detail" in result:
                detail = result["detail"]
                ok = result["ok"]
            else:
                detail = f"{event}: OK"
                ok = bool(result)
            results.append({"event": event, "success": ok})
            details.append(detail)
            print(f"  [{i+1}/{len(actions)}] {event} → {'OK' if ok else 'FAIL'}")

        ok = all(r["success"] for r in results)
        return {
            "success": ok,
            "message": f"连锁执行: {sum(r['success'] for r in results)}/{len(actions)} 成功\n  " + "\n  ".join(details),
            "task_id": None,
        }

    # ── Timer: 定时任务 ──

    def _dispatch_timer(self, command: dict) -> dict:
        """注册定时任务。"""
        trigger_time = command.get("trigger_time", "")
        repeat = command.get("repeat", "once")
        actions = command.get("actions", [])

        if not trigger_time or not actions:
            return {"success": False, "message": "定时任务缺少 trigger_time 或 actions", "task_id": None}

        task_id = self._next_task_id("timer")
        task = {
            "task_id": task_id,
            "trigger_time": trigger_time,
            "repeat": repeat,
            "actions": actions,
            "created_at": datetime.now().isoformat(),
            "status": "active",
        }

        self.timer_engine.register(task, self._execute_actions)
        return {
            "success": True,
            "message": f"定时任务已注册: {trigger_time} ({repeat})",
            "task_id": task_id,
        }

    # ── Condition: 条件任务 ──

    def _dispatch_condition(self, command: dict) -> dict:
        """注册条件任务。"""
        conditions = command.get("conditions", [])
        actions = command.get("actions", [])

        if not conditions or not actions:
            return {"success": False, "message": "条件任务缺少 conditions 或 actions", "task_id": None}

        task_id = self._next_task_id("cond")
        task = {
            "task_id": task_id,
            "conditions": conditions,
            "actions": actions,
            "created_at": datetime.now().isoformat(),
            "status": "active",
        }

        self.rule_engine.register(task, self._execute_actions)
        return {
            "success": True,
            "message": f"条件任务已注册: {len(conditions)} 个条件",
            "task_id": task_id,
        }

    # ── Delay: 延时任务 ──

    def _dispatch_delay(self, command: dict) -> dict:
        """注册延时任务。"""
        delay_minutes = command.get("delay_minutes", 0)
        actions = command.get("actions", [])

        if delay_minutes <= 0 or not actions:
            return {"success": False, "message": "延时任务缺少 delay_minutes 或 actions", "task_id": None}

        task_id = self._next_task_id("delay")
        task = {
            "task_id": task_id,
            "delay_minutes": delay_minutes,
            "actions": actions,
            "created_at": datetime.now().isoformat(),
            "execute_at": (datetime.now() + timedelta(minutes=delay_minutes)).isoformat(),
            "status": "pending",
        }

        self.delay_engine.register(task, self._execute_actions)
        return {
            "success": True,
            "message": f"延时任务已注册: {delay_minutes} 分钟后执行",
            "task_id": task_id,
        }

    # ── Cancel: 取消任务 ──

    def _dispatch_cancel(self, command: dict) -> dict:
        """取消已注册的定时/条件/延时任务。"""
        target_id = command.get("target_id")
        target = command.get("target", "")

        cancelled = False
        msg = ""

        if target_id:
            # 精确取消
            cancelled |= self.timer_engine.cancel(target_id)
            cancelled |= self.rule_engine.cancel(target_id)
            cancelled |= self.delay_engine.cancel(target_id)
            msg = f"任务 {target_id}" if cancelled else f"未找到任务 {target_id}"
        elif target:
            # 模糊取消（如"取消最近的定时任务"）
            if "定时" in target or "时间" in target:
                cancelled = self.timer_engine.cancel_latest()
                msg = "最近的定时任务"
            elif "条件" in target:
                cancelled = self.rule_engine.cancel_latest()
                msg = "最近的条件任务"
            elif "延时" in target or "倒计时" in target:
                cancelled = self.delay_engine.cancel_latest()
                msg = "最近的延时任务"
            else:
                # 尝试所有引擎
                cancelled = (
                    self.timer_engine.cancel_latest() or
                    self.rule_engine.cancel_latest() or
                    self.delay_engine.cancel_latest()
                )
                msg = "最近的任务"
        else:
            return {"success": False, "message": "取消指令缺少 target 或 target_id", "task_id": None}

        return {
            "success": cancelled,
            "message": f"已取消 {msg}" if cancelled else f"未找到 {msg}",
            "task_id": None,
        }

    # ── 公共方法 ──

    def _execute_actions(self, actions: list):
        """执行一组事件（由子系统回调）。"""
        for act in actions:
            event = act.get("event", "")
            params = act.get("params", {})
            action = {"event": event, "params": params}
            valid, _ = self.bus.validate_action(action)
            if valid:
                self.bus.dispatch(action)

    def _next_task_id(self, prefix: str) -> str:
        self._task_counter += 1
        return f"{prefix}_{self._task_counter:03d}"

    def list_tasks(self):
        """列出所有已注册的复杂任务。"""
        print("=" * 60)
        print("  已注册复杂任务")
        print("=" * 60)

        timers = self.timer_engine.list_all()
        if timers:
            print(f"\n  定时任务 ({len(timers)}):")
            for t in timers:
                print(f"    [{t['task_id']}] {t['trigger_time']} ({t['repeat']}) → {len(t['actions'])} 个动作")

        rules = self.rule_engine.list_all()
        if rules:
            print(f"\n  条件任务 ({len(rules)}):")
            for t in rules:
                conds = ", ".join([f"{c.get('sensor', c.get('type', '?'))} {c.get('operator', '')} {c.get('value', '')}" for c in t["conditions"]])
                print(f"    [{t['task_id']}] {conds} → {len(t['actions'])} 个动作")

        delays = self.delay_engine.list_all()
        if delays:
            print(f"\n  延时任务 ({len(delays)}):")
            for t in delays:
                print(f"    [{t['task_id']}] {t['delay_minutes']}分钟后 → {len(t['actions'])} 个动作")

        if not timers and not rules and not delays:
            print("  (无)")


# ═══════════════════════════════════════════════════════
#  TimerEngine — 定时任务子系统
# ═══════════════════════════════════════════════════════

class TimerEngine:
    """管理定时任务（一次性和重复性）。
    
    NOTE: 当前为模拟实现，实际部署时需接入 APScheduler / cron 等。
    当前实现仅在注册时打印信息，不真正调度（dry-run 模式）。
    """

    def __init__(self):
        self._tasks: dict[str, dict] = {}
        self._lock = threading.Lock()

    def register(self, task: dict, callback):
        with self._lock:
            self._tasks[task["task_id"]] = {**task, "callback": callback}
        print(f"[Timer] 注册: {task['task_id']} | 触发: {task['trigger_time']} | 重复: {task['repeat']}")
        print(f"         动作: {[a.get('event') for a in task['actions']]}")
        # TODO: 接入真实调度器（APScheduler / threading.Timer）

    def cancel(self, task_id: str) -> bool:
        with self._lock:
            if task_id in self._tasks:
                del self._tasks[task_id]
                print(f"[Timer] 已取消: {task_id}")
                return True
        return False

    def cancel_latest(self) -> bool:
        if not self._tasks:
            return False
        latest_id = list(self._tasks.keys())[-1]
        return self.cancel(latest_id)

    def list_all(self) -> list:
        """返回所有已注册的定时任务（不含 callback）。"""
        with self._lock:
            return [
                {k: v for k, v in t.items() if k != "callback"}
                for t in self._tasks.values()
            ]


# ═══════════════════════════════════════════════════════
#  RuleEngine — 条件任务子系统
# ═══════════════════════════════════════════════════════

class RuleEngine:
    """管理条件触发任务。
    
    NOTE: 当前为模拟实现。实际部署时需接入传感器数据源（HA / MQTT / 本地传感器）。
    当前实现仅在注册时打印规则，不真正监控条件。
    """

    def __init__(self):
        self._rules: dict[str, dict] = {}
        self._lock = threading.Lock()

    def register(self, rule: dict, callback):
        with self._lock:
            self._rules[rule["task_id"]] = {**rule, "callback": callback}
        conds = ", ".join([
            f"{c.get('sensor', c.get('type', '?'))} {c.get('operator', '')} {c.get('value', '')}"
            for c in rule["conditions"]
        ])
        print(f"[Rule] 注册: {rule['task_id']} | 条件: [{conds}]")
        print(f"       动作: {[a.get('event') for a in rule['actions']]}")
        # TODO: 接入传感器轮询 / HA WebSocket / MQTT 订阅

    def cancel(self, task_id: str) -> bool:
        with self._lock:
            if task_id in self._rules:
                del self._rules[task_id]
                print(f"[Rule] 已取消: {task_id}")
                return True
        return False

    def cancel_latest(self) -> bool:
        if not self._rules:
            return False
        latest_id = list(self._rules.keys())[-1]
        return self.cancel(latest_id)

    def list_all(self) -> list:
        """返回所有已注册的条件任务（不含 callback）。"""
        with self._lock:
            return [
                {k: v for k, v in r.items() if k != "callback"}
                for r in self._rules.values()
            ]


# ═══════════════════════════════════════════════════════
#  DelayEngine — 延时任务子系统
# ═══════════════════════════════════════════════════════

class DelayEngine:
    """管理延时任务（N 分钟后执行）。
    
    NOTE: 当前为模拟实现。实际部署时用 threading.Timer 或 asyncio。
    """

    def __init__(self):
        self._tasks: dict[str, dict] = {}
        self._lock = threading.Lock()

    def register(self, task: dict, callback):
        with self._lock:
            self._tasks[task["task_id"]] = {**task, "callback": callback}
        print(f"[Delay] 注册: {task['task_id']} | {task['delay_minutes']}分钟后执行")
        print(f"        动作: {[a.get('event') for a in task['actions']]}")
        # TODO: threading.Timer(delay_minutes * 60, lambda: callback(task['actions']))

    def cancel(self, task_id: str) -> bool:
        with self._lock:
            if task_id in self._tasks:
                del self._tasks[task_id]
                print(f"[Delay] 已取消: {task_id}")
                return True
        return False

    def cancel_latest(self) -> bool:
        if not self._tasks:
            return False
        latest_id = list(self._tasks.keys())[-1]
        return self.cancel(latest_id)

    def list_all(self) -> list:
        """返回所有已注册的延时任务（不含 callback）。"""
        with self._lock:
            return [
                {k: v for k, v in t.items() if k != "callback"}
                for t in self._tasks.values()
            ]
