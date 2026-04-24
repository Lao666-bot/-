# 智能家居语音控制系统 — 三层路由架构

```
用户语音输入
    ↓
┌─────────────────────────────────────────┐
│  Layer 1: TextCNN (~2ms)                │
│  高置信度意图分类 → 直接执行             │
│  176K 参数，覆盖 80%+ 常规指令          │
├─────────────────────────────────────────┤
│  Layer 2: Qwen3.5-0.8B (~200ms)         │
│  模糊指令/上下文推理/日常对话            │
│  LoRA 微调，处理 0.8B 能覆盖的智能需求   │
├─────────────────────────────────────────┤
│  Layer 3: 云端大模型 (~600ms)            │
│  开放域/联网搜索/复杂规划                │
│  Qwen API 兜底，终极处理能力             │
└─────────────────────────────────────────┘
```

## 路由策略

- `confidence >= 0.85` → L1 TextCNN 直接执行
- `0.20 < confidence < 0.85` → L2 Qwen-0.8B 推理
- `confidence <= 0.20` 或 L2 给出 null → L3 云端兜底

## 项目结构

```
.
├── interactive.py          # 主入口 — 三层路由交互
├── textcnn_infer.py        # L1: TextCNN 推理（字符级，176K 参数）
├── textcnn_train.py        # L1: TextCNN 训练脚本
├── textcnn_benchmark.py    # L1: TextCNN vs 0.8B 对比测试
├── lora_train.py           # L2: Qwen3.5-0.8B LoRA 微调
├── skill_executor.py       # EventBus 事件执行引擎（A+B 混合模式）
├── event_registry.json     # 事件注册表（A类/B类/场景）
├── cloud_service.py        # L3: 云端大模型服务
├── cloud_config.json       # L3: 云端 API 配置
├── smart_home_data.json    # 训练数据（405条）
├── textcnn_model/          # L1: TextCNN 模型权重（1MB）
├── bert_nlu.py             # [归档] BERT NLU 尝试（失败实验）
├── test_three_layer.py     # 三层路由自动化测试
└── benchmark_result.json   # Benchmark 结果数据
```

## 快速开始

```bash
# 环境要求: conda env llm_micro (PyTorch + transformers + peft)
conda activate llm_micro

# DRY-RUN 模式（仅看路由效果，不执行脚本）
python interactive.py

# EXEC 模式（真实执行控制脚本）
python interactive.py --exec

# L1-ONLY 模式（仅 TextCNN，适用于板子端）
python interactive.py --l1-only

# 运行三层路由测试
python test_three_layer.py
```

## 交互命令

| 命令 | 说明 |
|---|---|
| 直接输入 | L1→L2→L3 自动路由 |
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
