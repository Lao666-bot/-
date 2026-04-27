# Home Assistant 集成现状分析与发展方向

## 一、当前集成状态

### ✅ 已实现的功能

#### 1. 完整的 REST API 客户端 (`ha_client.py`)
- **核心能力**：
  - 调用 HA service（turn_on/turn_off/set_temperature 等）
  - 查询实体状态（单个/批量）
  - 获取所有实体列表
  - 连通性检测（ping/get_config）
- **配置方式**：
  - 支持 `ha_config.json` 配置文件
  - 支持环境变量覆盖（`HA_URL`, `HA_TOKEN`）
  - 多路径搜索（项目根目录 + `~/.config/smart_home/`）
- **实现质量**：纯 urllib 实现，无第三方依赖，代码健壮

#### 2. 事件到 HA API 的翻译层 (`ha_executor.py`)
- **核心能力**：
  - 事件名 → HA service 映射（由 `event_registry.json` 驱动）
  - room 参数 → entity_id 解析（通过 `_ha_entities` 映射）
  - 参数名翻译（`params_map`：模型参数 → HA 参数）
  - 固定参数注入（`_fixed` 字段，如 `hvac_mode: "cool"`）
  - 设备别名解析（通过 `DeviceManager`，优先级最高）
  - 状态查询与反馈生成（旧状态 → 新状态）
- **支持的设备域**：
  - light, climate, cover, media_player, switch
  - fan, humidifier, vacuum, air_quality
- **批量执行**：支持场景展开后的多事件批量调用

#### 3. 设备别名管理 (`device_manager.py`)
- **三层别名体系**：
  1. 自动发现（从 HA `/api/states` 拉取实体）
  2. 自定义别名（`device_aliases.json` 中 `custom_aliases`，优先级最高）
  3. 虚拟设备（不在 HA 中的设备，走脚本模式）
- **核心能力**：
  - 别名 → entity_id 反查（用于 HAExecutor 定位实体）
  - entity_id → 别名列表正查（用于生成设备清单注入 prompt）
  - 自动发现并保存 `discovered` 字段

#### 4. 完整的事件注册表 (`event_registry.json`)
- **`_ha_services`**：33 个事件的 HA 映射（light/climate/cover/media_player/switch/fan/humidifier/vacuum）
- **`_ha_entities`**：8 个域的 room → entity_id 映射模板
- **参数映射**：brightness → brightness_pct, temp → temperature 等

#### 5. 主程序集成 (`interactive.py`)
- **启动时**：
  - 尝试加载 `ha_config.json`
  - 创建 `HAClient` 并检测连通性
  - 创建 `HAExecutor` 并注入到 `EventBus`
  - 加载 `DeviceManager` 并自动发现设备
- **运行时**：
  - `EventBus.dispatch()` 时，如果 HA 已连接，优先调用 `ha_executor.execute()`
  - 支持 `:events` 命令查看所有映射

### ⚠️ 部分实现/待完善

1. **WebSocket 事件订阅**：`ha_client.py` 注释中提到支持，但未实现
2. **颜色名 → RGB 转换**：`light_set_color` 事件标注 `_note: "需额外做颜色名→RGB转换"`，未实现
3. **歌单/频道映射表**：`speaker_play` / `tv_set_channel` 标注需要映射表，未实现
4. **分区清扫**：`robot_set_area` 标注 `_note: "HA 原生不支持分区清扫，需集成自定义"`
5. **speed → percentage 映射**：`fan_set_speed` / `purifier_set_speed` 标注需要映射，未实现
6. **Mock HA Server**：项目中有 `mock_ha_server.py`，但未在主流程中使用

### ❌ 未实现

1. **传感器状态监控**：L2.5 Scheduler 中 `condition` 类型任务需要持续监控传感器，但未实现
2. **HA 事件订阅**：无法接收 HA 主动推送的状态变化事件
3. **HA 自动化集成**：无法与 HA 的 automation/script 互操作
4. **HA 插件模式**：当前是独立系统，无法作为 HA 的 custom_component 运行

---

## 二、集成可行性评估

### ✅ 完全可行

**结论**：当前项目**已经实现了与 Home Assistant 的完整集成**，可以直接使用。

**验证方式**：
1. 复制 `ha_config.example.json` 为 `ha_config.json`
2. 填入实际的 HA URL 和 Long-Lived Access Token
3. 运行 `python interactive.py --exec`
4. 输入 "开客厅灯"，系统会：
   - L1 TextCNN 识别为 `light_on`
   - EventBus 调用 `ha_executor.execute("light_on", {"room": "living_room"})`
   - HAExecutor 翻译为 `light.turn_on(entity_id="light.living_room")`
   - HAClient 发送 REST API 请求到 HA
   - 查询旧状态 → 新状态，生成反馈

**当前架构优势**：
- **解耦设计**：HA 集成是可选的，未配置时自动回退到脚本模式
- **双模式执行**：HA 模式（REST API）+ 脚本模式（subprocess）并存
- **灵活映射**：所有 event → HA service 映射由 JSON 驱动，易扩展
- **设备别名**：支持自然语言别名（"星星灯" → `light.bedroom_star`）

---

## 三、接下来的发展方向

### 方向 A：深化 HA 集成（推荐）

#### A1. 实现传感器状态监控（L2.5 Scheduler 的 `condition` 任务）

**需求**：
- 用户："温度超过 28 度自动开空调"
- L2 输出：`{"command_type": "condition", "sensor": "sensor.temperature", "operator": ">", "threshold": 28, "actions": [...]}`
- Scheduler 需要持续轮询 `sensor.temperature` 的状态

**实现方案**：
```python
# scheduler.py 中添加
class ConditionMonitor:
    def __init__(self, ha_client: HAClient):
        self.client = ha_client
        self.rules = []  # [(rule_id, sensor, operator, threshold, actions), ...]

    def add_rule(self, rule_id, sensor, operator, threshold, actions):
        self.rules.append((rule_id, sensor, operator, threshold, actions))

    def check_all(self):
        """每 N 秒调用一次，检查所有规则"""
        for rule_id, sensor, op, threshold, actions in self.rules:
            state = self.client.get_state(sensor)
            if state and self._eval(state["state"], op, threshold):
                # 触发 actions
                for action in actions:
                    bus.dispatch(action["event"], action.get("params", {}))
```

**工作量**：中等（2-3 天）

---

#### A2. 实现 HA WebSocket 事件订阅

**需求**：
- 当前只能主动查询状态，无法接收 HA 推送的状态变化
- 用户："灯关了之后提醒我" → 需要监听 `light.living_room` 的 `state_changed` 事件

**实现方案**：
```python
# ha_client.py 中添加
import websocket
import threading

class HAWebSocketClient:
    def __init__(self, url, token):
        self.ws_url = url.replace("http://", "ws://").replace("https://", "wss://") + "/api/websocket"
        self.token = token
        self.callbacks = {}  # entity_id -> [callback, ...]

    def subscribe(self, entity_id, callback):
        if entity_id not in self.callbacks:
            self.callbacks[entity_id] = []
        self.callbacks[entity_id].append(callback)

    def run(self):
        # 连接 WS，认证，订阅 state_changed 事件
        # 收到事件后调用对应的 callback
        pass
```

**工作量**：中等（3-4 天）

---

#### A3. 完善设备控制能力

**待实现功能**：
1. **颜色名 → RGB 转换**：
   ```python
   COLOR_MAP = {
       "红色": [255, 0, 0], "绿色": [0, 255, 0], "蓝色": [0, 0, 255],
       "暖白": [255, 244, 229], "冷白": [255, 255, 255],
       # ...
   }
   ```
2. **speed → percentage 映射**：
   ```python
   SPEED_MAP = {"低": 33, "中": 66, "高": 100, "1档": 33, "2档": 66, "3档": 100}
   ```
3. **歌单/频道映射表**：
   ```json
   {
     "playlists": {"轻音乐": "spotify:playlist:xxx", "流行": "spotify:playlist:yyy"},
     "channels": {"CCTV1": "1", "湖南卫视": "28"}
   }
   ```

**工作量**：小（1-2 天）

---

### 方向 B：边缘部署优化

#### B1. 实现 WebSocket Server（局域网多客户端）

**需求**：
- 当前是单机交互（`input()` 阻塞）
- 目标：IMX6ULL 板子通过 WS 连接到推理服务器

**实现方案**：
```python
# ws_server.py
import asyncio
import websockets
from interactive import route_input  # 提取路由逻辑为函数

async def handler(websocket, path):
    async for message in websocket:
        # message = {"text": "开灯", "session_id": "xxx"}
        response = await route_input(message["text"], session_id=message["session_id"])
        await websocket.send(json.dumps(response))

async def main():
    async with websockets.serve(handler, "0.0.0.0", 8765):
        await asyncio.Future()  # run forever

asyncio.run(main())
```

**工作量**：中等（3-5 天）

---

#### B2. L1-ONLY 模式优化（板子端）

**需求**：
- 板子内存有限（512MB），只能跑 TextCNN（1MB）
- 需要将 L2/L3 路由逻辑移到服务器端

**实现方案**：
- 板子端：ASR → TextCNN → WS 发送 `{"intent": "light_on", "confidence": 0.92}`
- 服务器端：
  - `confidence >= 0.85` → 直接执行
  - `confidence < 0.85` → L2 推理 → 执行

**工作量**：小（1-2 天）

---

### 方向 C：HA 插件模式（高级）

#### C1. 作为 HA Custom Component 运行

**需求**：
- 当前是独立系统，需要单独部署
- 目标：作为 HA 的 `custom_components/qwen_voice_control` 运行

**实现方案**：
```python
# custom_components/qwen_voice_control/__init__.py
async def async_setup(hass, config):
    # 加载 Qwen 模型
    # 注册 service: qwen_voice_control.process_text
    # 注册 intent: QwenIntent
    pass

# custom_components/qwen_voice_control/intent.py
class QwenIntent(intent.IntentHandler):
    async def async_handle(self, intent_obj):
        text = intent_obj.text_input
        # 调用 L0-L2 路由
        result = await route_input(text)
        # 返回 HA intent response
        return intent.IntentResponse(...)
```

**优势**：
- 与 HA 的 Assist/Conversation 集成
- 可以在 HA UI 中配置
- 可以与 HA 的 automation/script 互操作

**工作量**：大（1-2 周）

---

## 四、项目边界建议

### 核心边界（当前已实现，保持）

1. **四层路由架构**：L0 → L1 → L2 → L3，延迟与能力平衡
2. **事件驱动**：EventBus + event_registry.json 驱动
3. **双模式执行**：HA 模式（REST API）+ 脚本模式（subprocess）
4. **设备别名**：三层别名体系（自动发现 + 自定义 + 虚拟）
5. **六类 command_type**：simple / chain / timer / condition / delay / cancel

### 扩展边界（可选，按需实现）

1. **传感器监控**：condition 任务的持续监控（方向 A1）
2. **WebSocket 事件订阅**：接收 HA 推送的状态变化（方向 A2）
3. **WebSocket Server**：局域网多客户端接入（方向 B1）
4. **HA 插件模式**：作为 custom_component 运行（方向 C1）

### 不建议的方向（超出边界）

1. **完整的 HA 替代品**：HA 本身已经很成熟，不需要重复造轮子
2. **复杂的 UI**：当前是语音控制系统，不需要 Web UI
3. **多语言支持**：当前中文已足够，多语言会增加训练数据复杂度
4. **云端部署**：当前是局域网系统，云端部署涉及隐私和延迟问题

---

## 五、推荐的实施路线图

### 阶段 1：完善当前 HA 集成（1 周）
- [ ] 实现颜色名 → RGB 转换
- [ ] 实现 speed → percentage 映射
- [ ] 添加歌单/频道映射表
- [ ] 编写 HA 集成测试用例

### 阶段 2：实现传感器监控（1 周）
- [ ] 实现 ConditionMonitor 类
- [ ] 集成到 Scheduler
- [ ] 测试 "温度超过 28 度开空调" 等场景

### 阶段 3：WebSocket Server（1 周）
- [ ] 提取路由逻辑为独立函数
- [ ] 实现 WS Server
- [ ] 实现 WS Client（板子端）
- [ ] 测试局域网多客户端

### 阶段 4：HA WebSocket 订阅（可选，1 周）
- [ ] 实现 HAWebSocketClient
- [ ] 集成到 Scheduler
- [ ] 测试状态变化监听

---

## 六、总结

**当前状态**：✅ 已完全实现与 Home Assistant 的 REST API 集成，可直接使用

**核心优势**：
- 解耦设计，HA 集成是可选的
- 双模式执行（HA + 脚本）
- 灵活的事件映射机制
- 完整的设备别名体系

**推荐方向**：
1. **短期**：完善设备控制能力（颜色/速度/歌单映射）
2. **中期**：实现传感器监控（condition 任务）
3. **长期**：WebSocket Server（局域网部署）

**项目边界**：
- **保持**：四层路由 + 事件驱动 + 双模式执行
- **扩展**：传感器监控 + WS Server
- **不做**：HA 替代品 / 复杂 UI / 云端部署
