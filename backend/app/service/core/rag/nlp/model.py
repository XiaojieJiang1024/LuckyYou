from http import HTTPStatus

from openai import OpenAI
import dashscope
import numpy as np
from typing import List, Sequence

import os
from dotenv import load_dotenv

load_dotenv()

def get_keyword_context(
    text: str,
    keywords: list[str],
    radius: int = 80,
) -> tuple[str, list[str]]:
    """
    返回第一个命中关键词附近的上下文。

    如果没有命中关键词，则返回文本开头。
    """
    matched_keywords = [
        keyword
        for keyword in keywords
        if keyword and keyword in text
    ]

    if not matched_keywords:
        return text[:160], []

    positions = [
        (text.find(keyword), keyword)
        for keyword in matched_keywords
    ]
    position, keyword = min(positions, key=lambda item: item[0])

    start = max(0, position - radius)
    end = min(
        len(text),
        position + len(keyword) + radius,
    )

    return text[start:end], matched_keywords


def rerank_similarity(query, texts):
    api_key = os.getenv("DASHSCOPE_API_KEY")
    if not api_key:
        raise RuntimeError("缺少环境变量 DASHSCOPE_API_KEY")

    texts = list(texts)

    related_keywords = [
        query,
    ]

    # print(
    #     f"\n[rerank_similarity] "
    #     f"query={query!r} "
    #     f"n_texts={len(texts)}"
    # )

    # 重排前
    print("[rerank_similarity] 重排前（输入顺序）:")

    for index, text in enumerate(texts):
        context, matched = get_keyword_context(
            text=text,
            keywords=related_keywords,
            radius=80,
        )

        # print(
        #     f"  texts[{index}]: "
        #     f"length={len(text)} "
        #     f"matched={matched} "
        #     f"context={context!r}"
        # )

    resp = dashscope.TextReRank.call(
        model="qwen3-rerank",
        top_n=len(texts),
        query=query,
        documents=texts,
        api_key=api_key,
    )

    if not getattr(resp, "output", None):
        raise RuntimeError(
            f"DashScope rerank 调用失败：{resp}"
        )

    scores = np.zeros(len(texts), dtype=float)

    for result in resp.output.results:
        scores[result.index] = result.relevance_score

    # 重排后
    # print("[rerank_similarity] 重排后（按 rerank 分数降序）:")

    for rank, result in enumerate(resp.output.results):
        text = texts[result.index]

        context, matched = get_keyword_context(
            text=text,
            keywords=related_keywords,
            radius=100,
        )

        exact_match = query in text

        # print(
        #     f"  rank={rank} "
        #     f"orig_idx={result.index} "
        #     f"score={result.relevance_score:.4f} "
        #     f"exact_match={exact_match} "
        #     f"matched={matched} "
        #     f"context={context!r}"
        # )

    # print(
    #     "[rerank_similarity] 对齐后 scores="
    #     f"{np.round(scores, 4).tolist()}\n"
    # )

    return scores, None


def generate_embedding(text: str | List[str], api_key: str = None, base_url: str = None,
                       model_name: str = "text-embedding-v3",
                       dimensions: int = 1024,
                       encoding_format: str = "float",
                       max_batch_size: int = 10):
    api_key = os.getenv("DASHSCOPE_API_KEY")
    base_url = os.getenv("DASHSCOPE_BASE_URL")

    # 初始化 OpenAI 客户端
    client = OpenAI(
        api_key=api_key,
        base_url=base_url
    )

    # 如果是单个文本，直接处理
    if isinstance(text, str):
        try:
            completion = client.embeddings.create(
                model=model_name,
                input=text,
                dimensions=dimensions,
                encoding_format=encoding_format
            )
            return completion.data[0].embedding
        except Exception as e:
            print(f"OpenAI API 请求失败: {e}")
            return None

    # 如果是文本列表，需要分批处理
    if isinstance(text, list):
        all_embeddings = []

        # 分批处理
        for i in range(0, len(text), max_batch_size):
            batch = text[i:i + max_batch_size]

            try:
                completion = client.embeddings.create(
                    model=model_name,
                    input=batch,
                    dimensions=dimensions,
                    encoding_format=encoding_format
                )

                # 收集这一批的向量
                batch_embeddings = [item.embedding for item in completion.data]
                all_embeddings.extend(batch_embeddings)

            except Exception as e:
                print(f"OpenAI API 批量请求失败 (batch {i // max_batch_size + 1}): {e}")
                # 如果批量失败，为这一批添加空向量
                all_embeddings.extend([None] * len(batch))

        return all_embeddings


# 示例调用
if __name__ == "__main__":
    # 示例调用
    question = "法国的首都是哪里？"
    references = [
        {"id": 1, "content": "法国的首都是巴黎。"},
        {"id": 2, "content": "巴黎是欧洲的文化中心之一。"},
    ]
    session_id = "sd"

    # response = get_chat_completion_block(session_id, question, references)
    # print(response)
