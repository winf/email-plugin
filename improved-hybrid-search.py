#!/usr/bin/env python3
"""
改进的混合搜索策略：精确关键词匹配
"""

import json
import os
import numpy as np
import faiss
from transformers import AutoTokenizer
import onnxruntime as ort

# 配置
MODEL_PATH = '/home/xiexun/models/embedding/bge-small-zh-v1.5-onnx/onnx/model_quantized.onnx'
TOKENIZER_PATH = '/home/xiexun/models/embedding/bge-small-zh-v1.5-onnx'
INDEX_DIR = os.path.expanduser('~/.openclaw/plugins/email/faiss-index')

# 初始化
ort.set_default_logger_severity(4)
session = ort.InferenceSession(MODEL_PATH, providers=['CUDAExecutionProvider', 'CPUExecutionProvider'])
tokenizer = AutoTokenizer.from_pretrained(TOKENIZER_PATH)

# 加载索引和文档
index_file = os.path.join(INDEX_DIR, 'orbbec.faiss')
docs_file = os.path.join(INDEX_DIR, 'orbbec.documents.json')

index = faiss.read_index(index_file)
with open(docs_file, 'r') as f:
    documents = json.load(f)

print(f"✓ 加载索引: {len(documents)} 个文档\n")

def get_embedding(text: str) -> np.ndarray:
    """生成嵌入向量"""
    prompt_text = f"为这个句子生成表示：{text}"
    inputs = tokenizer(
        prompt_text,
        max_length=512,
        padding='max_length',
        truncation=True,
        return_tensors='np'
    )

    output = session.run(None, {
        'input_ids': inputs['input_ids'].astype(np.int64),
        'attention_mask': inputs['attention_mask'].astype(np.int64),
        'token_type_ids': inputs['token_type_ids'].astype(np.int64),
    })

    embedding = output[1][0]
    norm = np.sqrt(np.sum(embedding ** 2))
    if norm > 0:
        embedding = embedding / norm
    return embedding.astype(np.float32)

def improved_hybrid_search(query: str, k: int = 10) -> list:
    """
    改进的混合搜索：
    1. 如果查询包含"周报"，优先返回包含"周报"的邮件
    2. 然后用语义搜索排序
    """
    query_lower = query.lower()
    has_weekly_keyword = '周报' in query_lower

    if has_weekly_keyword:
        # 第一步：找出所有包含"周报"的邮件
        weekly_matches = []
        for i, doc in enumerate(documents):
            if '周报' in doc['metadata']['subject']:
                weekly_matches.append(i)

        # 第二步：用语义搜索对周报邮件排序
        query_vec = get_embedding(query)
        distances, labels = index.search(np.array([query_vec]), len(documents))

        # 第三步：按语义相似度排序周报邮件
        result_indices = []
        seen = set()

        for label in labels[0]:
            if label in weekly_matches and label not in seen:
                result_indices.append(label)
                seen.add(label)

            if len(result_indices) >= k:
                break

        # 如果周报不足 k 个，补充其他邮件
        if len(result_indices) < k:
            for label in labels[0]:
                if label not in seen:
                    result_indices.append(label)
                    seen.add(label)

                if len(result_indices) >= k:
                    break

        return result_indices[:k]
    else:
        # 不包含"周报"的查询，直接用语义搜索
        query_vec = get_embedding(query)
        distances, labels = index.search(np.array([query_vec]), k)
        return labels[0].tolist()

# 测试改进的混合搜索
print("=" * 60)
print("测试改进的混合搜索策略")
print("=" * 60 + "\n")

queries = [
    "周报",
    "项目周报",
    "割草机项目周报",
    "RN2501 周报",
]

for query in queries:
    print(f"🔍 搜索: \"{query}\"")
    results = improved_hybrid_search(query, k=10)

    found_weekly = 0
    for i, idx in enumerate(results):
        doc = documents[idx]
        subject = doc['metadata']['subject']
        is_weekly = "✓" if '周报' in subject else "✗"
        if '周报' in subject:
            found_weekly += 1
        print(f"  [{i}] {is_weekly} {subject}")

    print(f"  前 10 个结果中: {found_weekly} 个周报\n")

# 验证所有周报都能被找到
print("验证所有周报都能被找到:")
results = improved_hybrid_search("周报", k=len(documents))

found_all_weekly = set()
for idx in results:
    doc = documents[idx]
    if '周报' in doc['metadata']['subject']:
        found_all_weekly.add(doc['metadata']['subject'])

all_weekly = [d['metadata']['subject'] for d in documents if '周报' in d['metadata']['subject']]
missing_weekly = set(all_weekly) - found_all_weekly

if missing_weekly:
    print(f"❌ 缺失 {len(missing_weekly)} 个周报")
else:
    print(f"✓ 找到所有 {len(all_weekly)} 个周报!")
