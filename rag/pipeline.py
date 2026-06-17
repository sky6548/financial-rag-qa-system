"""
RAG核心流水线 - 检索增强生成
对应简历：RAG技术链路实现（提问→向量检索→上下文注入→模型生成）
"""
import sys
import os
from openai import OpenAI
from typing import List, Dict, Optional, Generator

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import (
    VLLM_API_BASE, VLLM_API_KEY, VLLM_MODEL_NAME,
    MAX_TOKENS, TEMPERATURE, TOP_P, TOP_K
)
from rag.vector_store import VectorStore


# RAG系统提示词 - 指导模型如何利用检索到的上下文回答问题
RAG_SYSTEM_PROMPT = """你是一个专业的金融业务助手，负责回答银行员工和客户关于金融业务的各类问题。

请严格遵循以下规则：
1. 仅根据提供的【参考资料】来回答问题，不要编造或猜测信息
2. 如果参考资料中没有相关信息，请明确告知用户"根据现有资料无法回答该问题"
3. 回答时要准确引用相关的条款编号和具体数据
4. 语言要专业、简洁、条理清晰
5. 如涉及具体数字（利率、额度、期限等），务必引用原文数据"""


def build_context(search_results: List[Dict]) -> str:
    """将检索结果拼接为上下文文本"""
    if not search_results:
        return "未检索到相关参考资料。"

    context_parts = []
    for i, result in enumerate(search_results, 1):
        source = result['metadata'].get('source', '未知')
        section = result['metadata'].get('section', '未知')
        text = result['text']
        context_parts.append(
            f"【参考资料{i}】来源: {source} - {section}\n{text}"
        )

    return "\n\n".join(context_parts)


def build_rag_messages(query: str, context: str) -> List[Dict]:
    """构建RAG消息列表（系统提示 + 上下文 + 用户问题）"""
    user_message = f"""【参考资料】
{context}

【用户问题】
{query}

请根据以上参考资料回答用户的问题。如果参考资料中没有相关信息，请明确告知。"""

    return [
        {"role": "system", "content": RAG_SYSTEM_PROMPT},
        {"role": "user", "content": user_message}
    ]


class RAGPipeline:
    """RAG流水线：检索 + 生成"""

    def __init__(self, vector_store: VectorStore):
        self.vector_store = vector_store
        self.llm_client = OpenAI(api_key=VLLM_API_KEY, base_url=VLLM_API_BASE)

    def ask(self, query: str, top_k: int = None) -> Dict:
        """
        完整的RAG问答（非流式）
        返回包含answer、sources、context的字典
        """
        top_k = top_k or TOP_K

        # 1. 向量检索
        search_results = self.vector_store.search(query, top_k=top_k)
        context = build_context(search_results)

        # 2. 构建消息
        messages = build_rag_messages(query, context)

        # 3. 调用大模型生成回答
        response = self.llm_client.chat.completions.create(
            model=VLLM_MODEL_NAME,
            messages=messages,
            max_tokens=MAX_TOKENS,
            temperature=TEMPERATURE,
            top_p=TOP_P,
            stream=False
        )

        answer = response.choices[0].message.content

        return {
            'answer': answer,
            'sources': search_results,
            'context': context
        }

    def ask_stream(self, query: str, top_k: int = None) -> Generator:
        """
        流式RAG问答
        yield: (event_type, data) 元组
        event_type: 'search' | 'token' | 'done'
        """
        top_k = top_k or TOP_K

        # 1. 向量检索
        search_results = self.vector_store.search(query, top_k=top_k)
        context = build_context(search_results)
        yield ('search', search_results)

        # 2. 构建消息
        messages = build_rag_messages(query, context)

        # 3. 流式调用大模型
        stream = self.llm_client.chat.completions.create(
            model=VLLM_MODEL_NAME,
            messages=messages,
            max_tokens=MAX_TOKENS,
            temperature=TEMPERATURE,
            top_p=TOP_P,
            stream=True
        )

        for chunk in stream:
            if chunk.choices[0].delta.content:
                yield ('token', chunk.choices[0].delta.content)

        yield ('done', None)
