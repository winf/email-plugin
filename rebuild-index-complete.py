#!/usr/bin/env python3
"""
完整的 FAISS 索引重建脚本
使用 L2 距离，只使用文本内容（不使用 HTML）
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

print("✓ 初始化完成\n")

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

# 扫描所有邮件 JSON 文件
print("扫描邮件文件...")
email_files = sorted([f for f in os.listdir(INDEX_DIR) if f.startswith('orbbec-') and f.endswith('.json')])
print(f"找到 {len(email_files)} 个邮件文件\n")

# 加载所有邮件
emails = []
for i, filename in enumerate(email_files):
    if i % 100 == 0:
        print(f"加载邮件: {i}/{len(email_files)}")

    with open(os.path.join(INDEX_DIR, filename), 'r') as f:
        email = json.load(f)
        emails.append(email)

print(f"✓ 加载 {len(emails)} 个邮件\n")

# 生成嵌入向量
print("生成嵌入向量...")
embeddings = []
for i, email in enumerate(emails):
    if i % 100 == 0:
        print(f"  {i}/{len(emails)}")

    # 只使用文本内容：发件人 + 标题 + 正文（不使用 HTML）
    text = f"From: {email['from']}\nSubject: {email['subject']}\n\n{email['text']}"
    vec = get_embedding(text)
    embeddings.append(vec)

embeddings = np.array(embeddings)
print(f"✓ 生成 {len(embeddings)} 个向量\n")

# 创建 L2 索引
print("创建 L2 索引...")
index = faiss.IndexFlatL2(embeddings.shape[1])
index.add(embeddings)

# 保存索引
index_file = os.path.join(INDEX_DIR, 'orbbec.faiss')
faiss.write_index(index, index_file)
print(f"✓ 保存索引到 {index_file}\n")

# 保存文档元数据
documents = []
for email in emails:
    doc = {
        'id': email['id'],
        'accountId': email['accountId'],
        'metadata': {
            'from': email['from'],
            'to': email['to'],
            'subject': email['subject'],
            'date': email['date'],
            'text': email['text'],
        }
    }
    documents.append(doc)

docs_file = os.path.join(INDEX_DIR, 'orbbec.documents.json')
with open(docs_file, 'w') as f:
    json.dump(documents, f)
print(f"✓ 保存文档到 {docs_file}\n")

# 测试搜索
print("=" * 60)
print("测试搜索功能")
print("=" * 60 + "\n")

# 统计周报邮件
all_weekly = [d for d in documents if '周报' in d['metadata']['subject']]
print(f"索引中包含'周报'的邮件: {len(all_weekly)} 个\n")

# 测试查询
queries = ["项目周报", "周报", "割草机项目周报"]
for query in queries:
    print(f"🔍 搜索: \"{query}\"")
    query_vec = get_embedding(query)
    distances, labels = index.search(np.array([query_vec]), 10)

    found_weekly = 0
    for label in labels[0]:
        doc = documents[label]
        if '周报' in doc['metadata']['subject']:
            found_weekly += 1

    print(f"  前 10 个结果中找到 {found_weekly} 个周报")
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
