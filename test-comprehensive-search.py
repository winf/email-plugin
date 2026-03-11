#!/usr/bin/env python3
"""
综合搜索测试：验证混合搜索策略
1. 周报搜索：返回所有周报邮件
2. 普通搜索：使用语义搜索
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

print(f"✓ 加载索引：{len(documents)} 个文档\n")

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

def hybrid_search(query: str, k: int = 20) -> list:
    """
    混合搜索策略：
    1. 如果查询包含"周报"，返回所有周报邮件，按语义相似度排序
    2. 否则使用普通语义搜索
    """
    query_lower = query.lower()
    has_weekly_keyword = '周报' in query_lower

    if has_weekly_keyword:
        # 周报查询：找出所有周报邮件，用语义搜索排序
        weekly_indices = set()
        for i, doc in enumerate(documents):
            if '周报' in doc['metadata']['subject']:
                weekly_indices.add(i)

        # 获取语义排序
        query_vec = get_embedding(query)
        distances, labels = index.search(np.array([query_vec]), len(documents))

        # 只返回周报邮件，按语义相似度排序
        result_indices = []
        for label in labels[0]:
            if label in weekly_indices:
                result_indices.append(label)

        return result_indices[:k], True  # True 表示使用了混合搜索
    else:
        # 普通查询：直接语义搜索
        query_vec = get_embedding(query)
        distances, labels = index.search(np.array([query_vec]), k)
        return labels[0].tolist(), False  # False 表示使用普通搜索

def analyze_results(results: list, query: str, is_hybrid: bool):
    """分析搜索结果"""
    print(f"\n{'='*60}")
    print(f"搜索：\"{query}\" (混合搜索：{'是' if is_hybrid else '否'})")
    print(f"返回 {len(results)} 个结果")
    print(f"{'='*60}")

    # 统计类型
    weekly_count = 0
    test_report_count = 0
    other_count = 0

    for idx in results:
        subject = documents[idx]['metadata']['subject']
        if '周报' in subject:
            weekly_count += 1
        elif '测试' in subject or '报告' in subject:
            test_report_count += 1
        else:
            other_count += 1

    print(f"结果分析:")
    print(f"  周报邮件：{weekly_count}")
    print(f"  测试/报告邮件：{test_report_count}")
    print(f"  其他邮件：{other_count}")

    # 显示前 10 个结果
    print(f"\n前 10 个结果:")
    for i, idx in enumerate(results[:10]):
        doc = documents[idx]
        subject = doc['metadata']['subject']
        tags = []
        if '周报' in subject:
            tags.append("周报")
        if '测试' in subject:
            tags.append("测试")
        if '报告' in subject:
            tags.append("报告")
        tag_str = f"[{','.join(tags)}]" if tags else ""
        print(f"  [{i}] {tag_str} {subject}")

    return {
        'weekly': weekly_count,
        'test_report': test_report_count,
        'other': other_count
    }

# 统计索引中的邮件类型
all_weekly = [d for d in documents if '周报' in d['metadata']['subject']]
all_test_reports = [d for d in documents if '测试' in d['metadata']['subject'] or '报告' in d['metadata']['subject']]

print(f"索引统计:")
print(f"  总邮件数：{len(documents)}")
print(f"  周报邮件：{len(all_weekly)}")
print(f"  测试/报告邮件：{len(all_test_reports)}")

# 测试周报搜索
print("\n" + "="*60)
print("测试 1: 周报搜索 (应该返回所有周报)")
print("="*60)

weekly_queries = ["周报", "项目周报", "割草机项目周报", "RN2501 周报"]
for query in weekly_queries:
    results, is_hybrid = hybrid_search(query, k=20)
    stats = analyze_results(results, query, is_hybrid)

    # 验证是否返回了所有周报
    if stats['weekly'] == len(all_weekly):
        print(f"  ✓ 返回了所有 {len(all_weekly)} 个周报")
    elif stats['weekly'] >= 15:
        print(f"  ✓ 返回了 {stats['weekly']} 个周报 (最多 20 个)")
    else:
        print(f"  ✗ 只返回了 {stats['weekly']} 个周报，应该有 {len(all_weekly)} 个")

# 测试普通搜索
print("\n" + "="*60)
print("测试 2: 普通搜索 (应该使用语义搜索)")
print("="*60)

normal_queries = [
    ("测试报告", "测试相关"),
    ("项目文档", "项目相关"),
    ("会议纪要", "会议相关"),
    ("需求评审", "评审相关"),
]

for query, desc in normal_queries:
    results, is_hybrid = hybrid_search(query, k=10)
    stats = analyze_results(results, query, is_hybrid)

    # 验证没有错误地使用混合搜索
    if not is_hybrid:
        print(f"  ✓ 正确使用普通语义搜索")
    else:
        print(f"  ✗ 错误地使用了混合搜索")

    # 显示最相关的结果类型
    if stats['test_report'] > 0:
        print(f"  找到 {stats['test_report']} 个测试/报告邮件")

# 验证所有周报都能被找到
print("\n" + "="*60)
print("验证：所有周报是否都能被找到")
print("="*60)

results, _ = hybrid_search("周报", k=len(documents))
found_weekly_subjects = set()
for idx in results:
    subject = documents[idx]['metadata']['subject']
    if '周报' in subject:
        found_weekly_subjects.add(subject)

all_weekly_subjects = set(d['metadata']['subject'] for d in all_weekly)
missing = all_weekly_subjects - found_weekly_subjects

if not missing:
    print(f"✓ 所有 {len(all_weekly)} 个周报都能被找到")
else:
    print(f"✗ 缺失 {len(missing)} 个周报:")
    for subject in sorted(missing):
        print(f"  - {subject}")

print("\n" + "="*60)
print("测试完成")
print("="*60)
