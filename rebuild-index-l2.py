#!/usr/bin/env python3
"""
使用 L2 距离重建 FAISS 索引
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

# 加载文档
docs_file = os.path.join(INDEX_DIR, 'orbbec.documents.json')
with open(docs_file, 'r') as f:
    documents = json.load(f)

print(f"加载 {len(documents)} 个文档")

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

# 生成所有文档的嵌入向量
print("生成嵌入向量...")
embeddings = []
for i, doc in enumerate(documents):
    if i % 100 == 0:
        print(f"  {i}/{len(documents)}")
    text = doc['metadata']['subject']
    vec = get_embedding(text)
    embeddings.append(vec)

embeddings = np.array(embeddings)
print(f"✓ 生成 {len(embeddings)} 个向量，维度: {embeddings.shape[1]}")

# 创建 L2 索引
print("创建 L2 索引...")
index = faiss.IndexFlatL2(embeddings.shape[1])
index.add(embeddings)

# 保存索引
index_file = os.path.join(INDEX_DIR, 'orbbec_l2.faiss')
faiss.write_index(index, index_file)
print(f"✓ 保存索引到 {index_file}")

# 测试搜索
print("\n测试搜索:")
query_vec = get_embedding("项目周报")
distances, labels = index.search(np.array([query_vec]), 10)

print("搜索 '项目周报' 结果 (距离越小越相似):")
for i, (label, distance) in enumerate(zip(labels[0], distances[0])):
    doc = documents[label]
    subject = doc['metadata']['subject']
    is_weekly = '周报' in subject
    marker = "✓" if is_weekly else "✗"
    print(f"  [{i}] {marker} 距离={distance:.4f} {subject}")
