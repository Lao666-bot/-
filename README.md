# 智能家居语音控制系统 — 四层路由架构

```
语音输入
    ↓
┌─────────────────────────────────────────┐
│  L0: 正则预过滤                         │
│  简单规则直跳执行，跳过模型推理          │
├─────────────────────────────────────────┤
│  L1: TextCNN (~2ms, 176K参数, 1MB)     │
│  高置信度意图分类 → 直接执行             │
│  覆盖 80%+ 常规指令，CPU 可跑           │
├─────────────────────────────────────────┤
│  L2: Qwen3.5-0.8B + LoRA (~200ms)      │
│  模糊指令 / 上下文推理 / 日常对话        │
│  输出 JSON 结构化动作或自然语言回复      │
├─────────────────────────────────────────┤
│  L2.5: Scheduler                       │
│  Timer / Rule / Delay 三类任务引擎      │
├─────────────────────────────────────────┤
│  L3: 云端大模型 (~600ms)                │
│  开放域 / 联网搜索 / 复杂规划           │
│  L2 主动上报 (action=cloud) 或兜底      │
└─────────────────────────────────────────┘
```

## 路由策略

| 条件 | 路由 | 说明 |
|---|---|---|
| L0 正则命中 | 直跳执行 | "开灯"、"开灯关电视"等 |
| `confidence >= 0.85` | L1 直达 | TextCNN 高置信 |
| `0.20 < confidence < 0.85` | L2 推理 | 0.8B 处理 |
| `confidence <= 0.20` | L3 云端 | 兜底 |
| L2 输出自然语言 | 结束 | L2 已处理 |
| L2 `action=cloud` | L3 上报 | 主动上报 |

## 项目结构

```
.
├── interactive.py          # 主入口 — 四层路由交互 + 事件执行
├── textcnn_infer.py        # L1: TextCNN 推理（字符级，预分配 GPU buffer）
├── textcnn_train.py        # L1: TextCNN 训练脚本
├── lora_train.py           # L2: Qwen3.5-0.8B LoRA 微调
├── build_mixed_data.py     # 训练数据生成/更新（增量去重）
├── skill_executor.py       # EventBus 事件执行引擎（A+B 混合模式）
├── event_registry.json     # 事件注册表（A类/B类/场景 + HA 映射）
├── scheduler.py            # L2.5: Timer/Rule/Delay 三类任务引擎
├── cloud_service.py        # L3: 云端大模型服务
├── cloud_config.json       # L3: 云端 API 配置（含 key，已 gitignore）
│
├── tests/
│   ├── test_three_layer.py     # 三层路由自动化测试
│   ├── test_complex.py         # 复杂场景测试（command_type 评分）
│   ├── test_offline.py         # 断网 fallback 测试
│   └── *.json                  # 测试结果快照
│
├── textcnn_model/              # L1: TextCNN 权重（1MB）
├── smart_home_lora/
│   ├── lora_adapter/           # LoRA 适配器（24MB）
│   └── merged_model/           # 合并后的完整模型（1.4GB）
├── Qwen3.5-0.8B/              # 基座模型权重（3.4GB，已 gitignore）
└── mixed_train_data.json       # 训练数据（645条，已 gitignore）
```

## 快速开始

```bash
# 环境要求: conda env llm_micro (PyTorch nightly cu128 + transformers + peft)
conda activate llm_micro

# DRY-RUN 模式（仅看路由效果，不执行脚本）
python interactive.py

# EXEC 模式（真实执行控制脚本）
python interactive.py --exec

# L1-ONLY 模式（仅 TextCNN，适用于板子端）
python interactive.py --l1-only

# 重新生成训练数据（增量，不会丢已有数据）
python build_mixed_data.py

# 运行测试
python tests/test_three_layer.py
python tests/test_complex.py
```

## 交互命令

| 命令 | 说明 |
|---|---|
| 直接输入 | L0→L1→L2→L3 自动路由 |
| `:q` / `quit` | 退出 |
| `:events` | 列出所有已注册事件 |
| `:layer1 <文本>` | 查看 TextCNN top-5 意图+路由预测 |
| `:t <0.0-2.0>` | 调整 temperature（默认 0.3） |
| `:raw` | 显示模型原始输出 |
| `:exec` / `:dry-run` | 切换执行/预览模式 |
| `:reset` | 清除对话历史 |

## 架构设计

### EventBus（事件驱动）
- **A 类事件**：固定参数，事件名即完整意图（如 `tv_on`、`robot_start`）
- **B 类事件**：槽位+默认值，模型可选覆盖（如 `ac_set_temp` 的 `temp` 参数）
- **场景事件**：自动展开为子事件序列（如 `scene_sleep` → 关灯+关电视+...）

### 参数填充优先级
```
模型输出 > 注册表 slots.default > global_slots.default
```

### TextCNN vs Qwen-0.8B

| 维度 | TextCNN | Qwen-0.8B |
|---|---|---|
| 参数量 | 176K | 800M |
| 推理速度 | ~2ms | ~200ms |
| 正常指令 | 92% | 98%+ |
| 模糊/省略 | 弱 | 强 |
| 多设备 | 不支持 | 支持 |
| 部署要求 | CPU 即可 | GPU |

### 部署架构（局域网）

```
IMX6ULL 板子 (512MB)          推理服务器 (PC/小主机, GPU)
┌─────────────────┐           ┌──────────────────────┐
│ ASR (~150MB)    │           │ TextCNN (1MB)        │
│ YOLO (~50MB)    │◄─WS JSON─►│ 0.8B+LoRA (需GPU)    │
│ WS 客户端       │           │ WS Server + 路由逻辑  │
└─────────────────┘           │ HA WebSocket Client  │
                              └──────────────────────┘
```
