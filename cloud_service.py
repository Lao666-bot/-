# -*- coding: utf-8 -*-
r"""
云端服务模块 — 大模型兜底
========================
当本地 0.8B 模型判定输入为非控制指令（event=null）时，
将请求上报到 Qwen API，由大模型处理查天气、安排计划、闲聊等高智能需求。

架构：
  用户输入 → 本地模型
    ├─ event != null → EventBus 本地执行
    └─ event == null → cloud_service.ask() → Qwen API → 回复用户

用法：
  from cloud_service import CloudService
  cloud = CloudService()
  reply = cloud.ask("今天天气怎么样？")
  # → "今天北京晴，温度15-25°C..."

  # 带上下文的多轮对话
  cloud = CloudService()
  reply = cloud.ask("帮我安排明天的计划", user_id="home")
  reply2 = cloud.ask("下午加一个会议", user_id="home")  # 会记得上文的计划
"""

import json
import os
from typing import Optional

from langchain_openai import ChatOpenAI
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage


# ═════════════════════════════════════════
#  配置
# ═════════════════════════════════════════

CONFIG_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "cloud_config.json")

DEFAULT_CONFIG = {
    "api_key": "",
    "base_url": "https://dashscope.aliyuncs.com/compatible-mode/v1",
    "model": "qwen-turbo",
    "temperature": 0.7,
    "max_tokens": 512,
    "max_history": 10,       # 每个用户最多保留的对话轮数
    "timeout": 15,           # API 超时秒数
}


# ═════════════════════════════════════════
#  CloudService
# ═════════════════════════════════════════

class CloudService:
    """云端大模型服务，负责处理本地模型无法响应的请求。"""

    def __init__(self, config_path: str = None):
        self.config = self._load_config(config_path)
        self._llm = self._init_llm()
        self._histories: dict[str, list] = {}  # user_id -> [Message, ...]
        self._system_prompt = self._build_system_prompt()

    # ── 初始化 ──

    def _load_config(self, config_path: str = None) -> dict:
        """加载配置，缺失则用默认值。"""
        path = config_path or CONFIG_PATH
        config = dict(DEFAULT_CONFIG)
        if os.path.isfile(path):
            with open(path, "r", encoding="utf-8") as f:
                user_config = json.load(f)
                config.update(user_config)
        return config

    def _init_llm(self) -> ChatOpenAI:
        """初始化 LangChain ChatOpenAI（兼容 Qwen API）。"""
        return ChatOpenAI(
            api_key=self.config["api_key"],
            base_url=self.config["base_url"],
            model=self.config["model"],
            temperature=self.config["temperature"],
            max_tokens=self.config["max_tokens"],
            timeout=self.config["timeout"],
        )

    def _build_system_prompt(self) -> str:
        """构建系统提示词，告知大模型自己的角色和能力边界。"""
        return (
            "你是一个智能家居助手的云端大脑。"
            "当本地控制系统无法处理用户的请求时，由你来回答。\n"
            "\n"
            "你的职责范围：\n"
            "- 回答常识性问题\n"
            "- 查询信息（天气、新闻、时间等）\n"
            "- 制定计划、安排日程\n"
            "- 闲聊、情感陪伴\n"
            "- 翻译、计算等通用能力\n"
            "\n"
            "你的限制：\n"
            "- 你**不能**控制任何家居设备（灯、空调、窗帘等由本地系统处理）\n"
            "- 如果用户要求控制设备，请礼貌告知这类操作由本地系统负责\n"
            "- 保持简洁，回复不要太长\n"
            "\n"
            "回复格式：直接回答用户的问题，不要加前缀或元说明。"
        )

    # ── 核心方法 ──

    def ask(self, user_input: str, user_id: str = "default",
            extra_context: str = None) -> str:
        """
        向云端大模型提问。

        Args:
            user_input:    用户原始输入
            user_id:       用户标识（用于维护多轮对话上下文）
            extra_context: 额外上下文（如本地模型转述的原始意图）

        Returns:
            大模型的文本回复
        """
        if not self.config.get("api_key"):
            return "[云端服务未配置 API Key]"

        # 构建消息列表
        messages = [SystemMessage(content=self._system_prompt)]

        # 加载历史
        history = self._histories.get(user_id, [])
        for msg in history:
            messages.append(msg)

        # 组装用户消息
        content = user_input
        if extra_context:
            content = f"[本地模型转述] {extra_context}\n\n[用户原始输入] {user_input}"
        messages.append(HumanMessage(content=content))

        # 调用 API
        try:
            response = self._llm.invoke(messages)
            reply = response.content.strip()
        except Exception as e:
            reply = f"[云端服务异常] {e}"

        # 保存历史
        self._histories.setdefault(user_id, []).append(HumanMessage(content=user_input))
        self._histories[user_id].append(AIMessage(content=reply))
        self._trim_history(user_id)

        return reply

    def ask_stream(self, user_input: str, user_id: str = "default"):
        """
        流式输出（用于实时打字效果）。

        Yields:
            str: 每次产出的一小段文本
        """
        if not self.config.get("api_key"):
            yield "[云端服务未配置 API Key]"
            return

        messages = [SystemMessage(content=self._system_prompt)]
        history = self._histories.get(user_id, [])
        for msg in history:
            messages.append(msg)
        messages.append(HumanMessage(content=user_input))

        try:
            collected = ""
            for chunk in self._llm.stream(messages):
                token = chunk.content
                if token:
                    collected += token
                    yield token

            # 保存历史
            self._histories.setdefault(user_id, []).append(HumanMessage(content=user_input))
            self._histories[user_id].append(AIMessage(content=collected))
            self._trim_history(user_id)
        except Exception as e:
            yield f"[云端服务异常] {e}"

    # ── 历史管理 ──

    def _trim_history(self, user_id: str):
        """保留最近 N 轮对话。"""
        max_rounds = self.config.get("max_history", 10) * 2  # 每轮 = human + ai
        history = self._histories.get(user_id, [])
        if len(history) > max_rounds:
            self._histories[user_id] = history[-max_rounds:]

    def clear_history(self, user_id: str = None):
        """清除对话历史。"""
        if user_id:
            self._histories.pop(user_id, None)
        else:
            self._histories.clear()

    # ── 工具方法 ──

    def is_configured(self) -> bool:
        """检查 API Key 是否已配置。"""
        return bool(self.config.get("api_key"))

    def reload_config(self):
        """重新加载配置文件。"""
        self.config = self._load_config()
        self._llm = self._init_llm()


# ═════════════════════════════════════════
#  便捷函数
# ═════════════════════════════════════════

_default_instance: Optional[CloudService] = None


def get_cloud_service() -> CloudService:
    """获取全局单例（懒加载）。"""
    global _default_instance
    if _default_instance is None:
        _default_instance = CloudService()
    return _default_instance
