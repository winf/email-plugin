#!/usr/bin/env python3
"""
改进的搜索策略：混合关键词匹配和语义搜索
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

def hybrid_search(query: str, k: int = 10, keywords: list = None) -> list:
    """
    混合搜索：先用关键词过滤，再用语义搜索排序
    """
    if keywords is None:
        keywords = []

    # 第一步：关键词过滤
    keyword_matches = []
    for i, doc in enumerate(documents):
        subject = doc['metadata']['subject'].lower()
        query_lower = query.lower()

        # 检查是否包含关键词
        has_keyword = any(kw.lower() in subject for kw in keywords)
        # 检查是否包含查询词
        has_query = query_lower in subject

        if has_keyword or has_query:
            keyword_matches.append(i)

    # 第二步：语义搜索
    query_vec = get_embedding(query)
    distances, labels = index.search(np.array([query_vec]), len(documents))

    # 第三步：合并结果（关键词匹配优先）
    result_indices = []
    seen = set()

    # 先加入关键词匹配的结果
    for idx in keyword_matches:
        if idx not in seen:
            result_indices.append(idx)
            seen.add(idx)

    # 再加入语义搜索的结果
    for label in labels[0]:
        if label not in seen:
            result_indices.append(label)
            seen.add(label)

    return result_indices[:k]

# 测试混合搜索
print("=" * 60)
print("测试混合搜索策略")
print("=" * 60 + "\n")

queries = [
    ("周报", ["周报"]),
    ("项目周报", ["周报", "项目"]),
    ("割草机项目周报", ["周报", "割草机"]),
]

for query, keywords in queries:
    print(f"🔍 搜索: \"{query}\" (关键词: {keywords})")
    results = hybrid_search(query, k=10, keywords=keywords)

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
results = hybrid_search("周报", k=len(documents), keywords=["周报"])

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
