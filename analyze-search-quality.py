#!/usr/bin/env python3
"""
测试不同的搜索策略来改进周报搜索排名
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

# 统计周报邮件
all_weekly = [d for d in documents if '周报' in d['metadata']['subject']]
print(f"索引中包含'周报'的邮件: {len(all_weekly)} 个\n")

# 测试不同的查询方式
queries = [
    ("周报", "直接搜索"),
    ("项目周报", "项目周报"),
    ("割草机项目周报", "割草机项目周报"),
    ("RN2501 RN2502 周报", "项目代码+周报"),
]

for query, desc in queries:
    print(f"🔍 {desc}: \"{query}\"")
    query_vec = get_embedding(query)
    distances, labels = index.search(np.array([query_vec]), 30)

    found_weekly = []
    found_other = []

    for i, label in enumerate(labels[0]):
        doc = documents[label]
        subject = doc['metadata']['subject']
        if '周报' in subject:
            found_weekly.append((i, subject, distances[0][i]))
        else:
            found_other.append((i, subject, distances[0][i]))

    print(f"  前 30 个结果中: {len(found_weekly)} 个周报, {len(found_other)} 个其他")

    if found_weekly:
        print(f"  周报排名: {[pos for pos, _, _ in found_weekly[:5]]}")
        print(f"  第一个周报: 位置 {found_weekly[0][0]}, {found_weekly[0][1]}")

    print()

# 分析问题
print("=" * 60)
print("分析问题")
print("=" * 60)

# 比较周报和非周报的相似度分布
query_vec = get_embedding("周报")
distances, labels = index.search(np.array([query_vec]), len(documents))

weekly_distances = []
other_distances = []

for label in labels[0]:
    doc = documents[label]
    idx = np.where(labels[0] == label)[0][0]
    dist = distances[0][idx]

    if '周报' in doc['metadata']['subject']:
        weekly_distances.append(dist)
    else:
        other_distances.append(dist)

print(f"\n周报邮件相似度统计:")
print(f"  最小: {min(weekly_distances):.4f}")
print(f"  最大: {max(weekly_distances):.4f}")
print(f"  平均: {np.mean(weekly_distances):.4f}")

print(f"\n非周报邮件相似度统计:")
print(f"  最小: {min(other_distances):.4f}")
print(f"  最大: {max(other_distances):.4f}")
print(f"  平均: {np.mean(other_distances):.4f}")

print(f"\n问题: 周报和非周报的相似度分布重叠，导致排名不好")
