import os
import re

import dashscope
import numpy as np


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

    print(
        f"\n[rerank_similarity] "
        f"query={query!r} "
        f"n_texts={len(texts)}"
    )

    # 重排前
    print("[rerank_similarity] 重排前（输入顺序）:")

    for index, text in enumerate(texts):
        context, matched = get_keyword_context(
            text=text,
            keywords=related_keywords,
            radius=80,
        )

        print(
            f"  texts[{index}]: "
            f"length={len(text)} "
            f"matched={matched} "
            f"context={context!r}"
        )

    resp = dashscope.TextReRank.call(
        model="gte-rerank",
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
    print("[rerank_similarity] 重排后（按 rerank 分数降序）:")

    for rank, result in enumerate(resp.output.results):
        text = texts[result.index]

        context, matched = get_keyword_context(
            text=text,
            keywords=related_keywords,
            radius=100,
        )

        exact_match = query in text

        print(
            f"  rank={rank} "
            f"orig_idx={result.index} "
            f"score={result.relevance_score:.4f} "
            f"exact_match={exact_match} "
            f"matched={matched} "
            f"context={context!r}"
        )

    print(
        "[rerank_similarity] 对齐后 scores="
        f"{np.round(scores, 4).tolist()}\n"
    )

    return scores, None