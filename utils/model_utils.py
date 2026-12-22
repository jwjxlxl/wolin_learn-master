"""
项目共享工具模块

提供统一的模型获取接口和通用工具：
  - get_qwen_client():  阿里云 Qwen 云端模型（需要 API Key）
  - get_model():        通用模型获取（默认 Ollama 本地，可选云端）
  - setup_encoding():   设置 stdout 为 UTF-8（Windows 中文环境防乱码）
"""

import os
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI


def get_qwen_client(model_name="qwen-plus", **model_options):
    """
    获取阿里云通义千问 (Qwen) 大模型客户端实例。

    Args:
        model_name: 模型名称，默认为 qwen-plus
        model_options: 可选客户端参数，如 temperature、timeout、max_retries

    Returns:
        ChatOpenAI 实例，如果配置无效则返回 None
    """
    load_dotenv()

    api_key = os.getenv("ALIYUN_API_KEY")
    if not api_key or api_key == "sk-your-aliyun-api-key-here":
        print("警告：未配置有效的 ALIYUN_API_KEY")
        print("提示：请在 .env 文件中配置你的阿里云 DashScope API Key")
        return None

    return ChatOpenAI(**{
        "model": model_name,
        "api_key": api_key,
        "base_url": "https://dashscope.aliyuncs.com/compatible-mode/v1",
        **model_options,
    })


def get_model(provider: str = None, **model_options):
    """
        根据服务商名称返回对应的模型实例。
        默认使用 Ollama 本地模型（qwen3.5:2b）。

        model_options 可传模型名称、温度、超时等客户端参数，省略时保持原有默认值。
        """
    if provider is None or provider == "ollama":
        from langchain_ollama import ChatOllama
        return ChatOllama(**{"model": "qwen3.5:2b", **model_options})

    elif provider == "qwen":
        import os
        from dotenv import load_dotenv
        from langchain_openai import ChatOpenAI
        load_dotenv()

        return ChatOpenAI(**{
            "model": "qwen-plus",
            "api_key": os.getenv("ALIYUN_API_KEY"),
            "base_url": "https://dashscope.aliyuncs.com/compatible-mode/v1",
            **model_options,
        })

    elif provider == "deepseek":
        import os
        from dotenv import load_dotenv
        from langchain_openai import ChatOpenAI
        load_dotenv()
        return ChatOpenAI(**{
            "model": "deepseek-chat",
            "api_key": os.getenv("DEEPSEEK_API_KEY"),
            "base_url": "https://api.deepseek.com",
            **model_options,
        })
    # 增加智普的模型，增加GPT模型

    else:
        raise ValueError(f"不支持的服务商: {provider}")


def setup_encoding():
    """设置 stdout 为 UTF-8（Windows 中文环境必需，防止中文/emoji 乱码）。"""
    import sys
    import io
    sys.stdout = io.TextIOWrapper(
        sys.stdout.buffer, encoding='utf-8', errors='replace', line_buffering=True
    )
