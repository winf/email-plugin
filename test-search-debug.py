#!/usr/bin/env python3
"""
测试向量归一化和 FAISS 搜索
"""

import json
import os
import sys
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

print(f"✓ 加载索引: {len(documents)} 个文档")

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
    # L2 归一化
    norm = np.sqrt(np.sum(embedding ** 2))
    if norm > 0:
        embedding = embedding / norm
    return embedding.astype(np.float32)

# 测试向量归一化
print("\n测试向量归一化:")
vec1 = get_embedding("项目周报")
vec2 = get_embedding("割草机项目周报")
print(f"  向量1 范数: {np.sqrt(np.sum(vec1 ** 2)):.6f}")
print(f"  向量2 范数: {np.sqrt(np.sum(vec2 ** 2)):.6f}")
print(f"  向量1 和 向量2 的 IP 距离: {np.dot(vec1, vec2):.6f}")

# 测试搜索
print("\n搜索 '项目周报':")
query_vec = get_embedding("项目周报")
distances, labels = index.search(np.array([query_vec]), 10)

for i, (label, distance) in enumerate(zip(labels[0], distances[0])):
    doc = documents[label]
    subject = doc['metadata']['subject']
    is_weekly = '周报' in subject
    marker = "✓" if is_weekly else "✗"
    print(f"  [{i}] {marker} 距离={distance:.4f} {subject}")
