#!/usr/bin/env python3
"""
检查 FAISS 索引中的向量是否被正确归一化
"""

import json
import os
import numpy as np
import faiss

INDEX_DIR = os.path.expanduser('~/.openclaw/plugins/email/faiss-index')
index_file = os.path.join(INDEX_DIR, 'orbbec.faiss')
docs_file = os.path.join(INDEX_DIR, 'orbbec.documents.json')

index = faiss.read_index(index_file)
with open(docs_file, 'r') as f:
    documents = json.load(f)

print(f"索引类型: {type(index)}")
print(f"向量维度: {index.d}")
print(f"向量数量: {index.ntotal}")

# 获取前几个向量并检查其范数
print("\n检查前 5 个向量的范数:")
for i in range(min(5, index.ntotal)):
    vec = index.reconstruct(i)
    norm = np.sqrt(np.sum(vec ** 2))
    print(f"  向量 {i}: 范数={norm:.6f}")

# 检查是否应该使用 L2 距离而不是 IP 距离
print("\n建议: 使用 L2 距离而不是 IP 距离")
print("原因: IP 距离对于非单位向量的效果不好")
print("解决方案: 重建索引时使用 IndexFlatL2 而不是 IndexFlatIP")
