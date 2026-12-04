# DeepSeek(OpenAI 兼容协议)的 LLM 调用封装:普通调用 + 流式调用
from openai import OpenAI

from base.config import config
from base.logger import logger

# 全项目共用的客户端;timeout 防止挂起的流阻塞服务(评审 C1:默认 600s 太长)
client = OpenAI(
    api_key=config.OPENAI_API_KEY,
    base_url=config.OPENAI_BASE_URL,
    timeout=60,
)

# 对外错误文案(PRD 7.3:不向用户暴露内部异常,细节只进日志)
LLM_ERROR_MESSAGE = "抱歉,回答生成服务暂时不可用,请稍后重试。"


def call_llm(prompt, system="", temperature=0.1):
    """一次调用,返回完整回答文本;出错时返回友好文案,不抛异常"""
    messages = []
    if system:
        messages.append({"role": "system", "content": system})
    messages.append({"role": "user", "content": prompt})
    try:
        completion = client.chat.completions.create(
            model=config.LLM_MODEL,
            messages=messages,
            temperature=temperature,
        )
        if completion.choices:
            return completion.choices[0].message.content or ""
        return LLM_ERROR_MESSAGE
    except Exception as e:
        logger.error(f"LLM API (call_llm) 调用失败: {e}")
        return LLM_ERROR_MESSAGE


def stream_llm(messages, temperature=0.1):
    """流式调用,逐段 yield 文本增量;出错时 yield 友好文案"""
    try:
        stream = client.chat.completions.create(
            model=config.LLM_MODEL,
            messages=messages,
            temperature=temperature,
            stream=True,
        )
        for chunk in stream:
            if chunk.choices and chunk.choices[0].delta.content:
                yield chunk.choices[0].delta.content
    except Exception as e:
        logger.error(f"LLM API (stream_llm) 调用失败: {e}")
        yield LLM_ERROR_MESSAGE


if __name__ == "__main__":
    print(call_llm("回复:收到"))
