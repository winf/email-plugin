#!/usr/bin/env python3
"""
测试 FAISS 搜索是否能找到所有周报邮件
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

# 测试搜索
queries = ["项目周报", "周报", "割草机项目周报"]
for query in queries:
    print(f"🔍 搜索: \"{query}\"")
    query_vec = get_embedding(query)
    distances, labels = index.search(np.array([query_vec]), 20)

    found_weekly = 0
    for label in labels[0]:
        doc = documents[label]
        if '周报' in doc['metadata']['subject']:
            found_weekly += 1

    print(f"  前 20 个结果中找到 {found_weekly} 个周报")
    print(f"  前 5 个结果:")
    for i, label in enumerate(labels[0][:5]):
        doc = documents[label]
        subject = doc['metadata']['subject']
        is_weekly = "✓" if '周报' in subject else "✗"
        print(f"    [{i}] {is_weekly} {subject}")
    print()

# 验证所有周报都能被找到
print("验证所有周报都能被找到:")
query_vec = get_embedding("周报")
distances, labels = index.search(np.array([query_vec]), len(documents))

found_all_weekly = set()
for label in labels[0]:
    doc = documents[label]
    if '周报' in doc['metadata']['subject']:
        found_all_weekly.add(doc['metadata']['subject'])

missing_weekly = set(d['metadata']['subject'] for d in all_weekly) - found_all_weekly
if missing_weekly:
    print(f"❌ 缺失 {len(missing_weekly)} 个周报:")
    for subject in sorted(missing_weekly):
        print(f"  - {subject}")
else:
    print(f"✓ 找到所有 {len(all_weekly)} 个周报!")
