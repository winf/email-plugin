#!/usr/bin/env python3
"""
BGE 嵌入生成服务 - 用于 Node.js 调用
支持 GPU 加速（cuDNN 9 + CUDA 12）
"""

import sys
import json
import numpy as np
import os
import argparse

# 抑制 ONNX Runtime 的警告输出
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'

import onnxruntime as ort
ort.set_default_logger_severity(4)  # 4 = FATAL

from transformers import AutoTokenizer

# 模型路径 - 可通过环境变量配置
import os

MODEL_PATH = os.environ.get('EMBEDDING_MODEL_PATH',
    os.path.expanduser('~/models/embedding/bge-small-zh-v1.5-onnx/onnx/model_quantized.onnx'))
TOKENIZER_PATH = os.environ.get('EMBEDDING_TOKENIZER_PATH',
    os.path.expanduser('~/models/embedding/bge-small-zh-v1.5-onnx'))

# 解析命令行参数
parser = argparse.ArgumentParser()
parser.add_argument('--device', type=str, default='cuda', help='Device to use: cuda or cpu')
args, unknown = parser.parse_known_args()

# 初始化会话（根据设备选择 provider）
if args.device == 'cpu':
    providers = ['CPUExecutionProvider']
    print(f"[Embedding] Using CPU provider", file=sys.stderr)
else:
    providers = ['CUDAExecutionProvider', 'CPUExecutionProvider']
    print(f"[Embedding] Using CUDA provider", file=sys.stderr)

session = ort.InferenceSession(
    MODEL_PATH,
    providers=providers
)

# 加载 tokenizer
tokenizer = AutoTokenizer.from_pretrained(TOKENIZER_PATH)

def get_embedding(text: str) -> list:
    """获取文本的 512 维嵌入向量"""
    # BGE 模型需要添加 prompt prefix
    prompt_text = f"为这个句子生成表示：{text}"

    # 使用正确的 tokenizer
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

    # sentence_embedding 是第二个输出
    embedding = output[1][0].tolist()
    return embedding

if __name__ == '__main__':
    try:
        # 支持命令行参数进行测试
        if len(sys.argv) > 1 and sys.argv[1] == 'test':
            print(json.dumps({'success': True, 'message': 'Python embedding service is ready'}))
            sys.exit(0)

        # 从标准输入读取 JSON
        input_data = json.load(sys.stdin)
        texts = input_data.get('texts', [])

        if not texts:
            print(json.dumps({'success': False, 'error': 'No texts provided'}))
            sys.exit(1)

        embeddings = []
        for text in texts:
            embedding = get_embedding(text)
            embeddings.append(embedding)

        print(json.dumps({
            'success': True,
            'embeddings': embeddings,
            'count': len(embeddings),
        }))
    except Exception as e:
        print(json.dumps({
            'success': False,
            'error': str(e),
        }))
        sys.exit(1)