#!/usr/bin/env python3
"""
直接测试 FAISS 搜索功能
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

if not os.path.exists(index_file) or not os.path.exists(docs_file):
    print(f"❌ 索引文件不存在: {index_file} 或 {docs_file}")
    sys.exit(1)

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

def search(query: str, k: int = 5):
    """搜索"""
    print(f"\n🔍 搜索: \"{query}\"")

    query_vec = get_embedding(query)
    distances, labels = index.search(np.array([query_vec]), k)

    print(f"结果 (距离越小越相似):")
    for i, (label, distance) in enumerate(zip(labels[0], distances[0])):
        doc = documents[label]
        print(f"  [{i}] 距离={distance:.4f} 主题: {doc['metadata']['subject']}")

# 测试搜索
search("项目周报")
search("周报")
search("割草机")
