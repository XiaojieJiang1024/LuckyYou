from typing import Any

from backend.app.service.core.rag.nlp.search_v2 import Dealer
from backend.app.service.core.rag.utils.es_conn import ESConnection

import json

# 创建 ElasticsearchConnection 实例
es_connection = ESConnection()

# 创建 Dealer 实例
dealer = Dealer(dataStore=es_connection)


# def retrieve_content(indexNames: str, question: str,page_size=10):
#     # 执行搜索
#     results = dealer.retrieval(question=question,
#                                embd_mdl=None,
#                                tenant_ids=indexNames,
#                                kb_ids=None,
#                                vector_similarity_weight=0.6,
#                                page=1,
#                                page_size=page_size
#                                )
#
#     # 提取 chunks 中的信息
#     extracted_data = []
#
#     for i, chunk in enumerate(results['chunks'], start=1):
#         content_with_weight = chunk.get('content_with_weight', 'N/A')
#         # similarity = chunk.get('similarity', 'N/A')
#         # vector_similarity = chunk.get('vector_similarity', 'N/A')
#         # term_similarity = chunk.get('term_similarity', 'N/A')
#         doc_id = chunk.get('doc_id', 'N/A')
#         docnm = chunk.get('docnm_kwd', 'N/A')
#         docnm = docnm.split("/")[-1]
#
#         message = {
#             "id": i,
#             "document_id": doc_id,
#             "document_name": docnm,
#             'content_with_weight': content_with_weight,
#         }
#
#         extracted_data.append(message)
#
#     return extracted_data

def retrieve_content(
    indexNames: str,
    question: str,
    page_size: int = 10,
) -> list[dict[str, Any]]:
    results = dealer.retrieval(
        question=question,
        embd_mdl=None,
        tenant_ids=indexNames,
        kb_ids=None,
        vector_similarity_weight=0.6,
        page=1,
        page_size=page_size,
    )

    chunks = results.get("chunks", [])
    extracted_data: list[dict[str, Any]] = []

    for index, chunk in enumerate(chunks, start=1):
        content = chunk.get("content_with_weight") or ""

        # 没有正文的检索结果一般不需要传给大模型
        if not content.strip():
            continue

        document_name = chunk.get("docnm_kwd") or "N/A"
        document_name = document_name.replace("\\", "/").split("/")[-1]

        extracted_data.append({
            "id": index,
            "document_id": chunk.get("doc_id") or "N/A",
            "document_name": document_name,
            "content_with_weight": content,
            "similarity": float(chunk.get("similarity", 0.0)),
            "vector_similarity": float(
                chunk.get("vector_similarity", 0.0)
            ),
            "term_similarity": float(
                chunk.get("term_similarity", 0.0)
            ),
            "exact_match": bool(
                chunk.get("exact_match", False)
            ),
        })

    return extracted_data


if __name__ == '__main__':
    # res = retrieve_content(question="丙辰、庚寅", indexNames="三滴天髓的结果")
    res = retrieve_content(indexNames="三命通会的结果",question="己未日日乙亥时")
    # print(res)
    print(res[0])
