#!/usr/bin/env python3
"""
BGE 模型推理测试（CPU 模式，修复数据类型）
"""

import onnxruntime as ort
import numpy as np
import time

MODEL_PATH = '/home/xiexun/models/embedding/bge-small-zh-v1.5-onnx/onnx/model_quantized.onnx'

print('🧪 BGE 模型推理测试（CPU 模式）\n')

# 检查可用 providers
print('📊 可用执行提供者:', ort.get_available_providers())
print('')

# 创建 CPU 会话
print('💻 创建 CPU 会话...')
session = ort.InferenceSession(
    MODEL_PATH,
    providers=['CPUExecutionProvider']
)
print('✅ 会话创建成功！\n')

# 输入输出信息
inputs = session.get_inputs()
outputs = session.get_outputs()
print('📝 输入:')
for i in inputs:
    print(f'   - {i.name}: {i.shape} ({i.type})')
print('📤 输出:')
for o in outputs:
    print(f'   - {o.name}: {o.shape} ({o.type})')
print('')

# 测试文本
test_texts = [
    '你好，世界',
    '这是一个中文嵌入模型测试',
    'GPU 加速真快',
    'OpenClaw 邮箱插件',
    '风筝是个好名字',
]

print('🚀 开始推理测试...\n')

results = []
for text in test_texts:
    print(f'📝 测试文本："{text}"')
    
    # 简化的 tokenization
    tokens = [101] + [100 + i for i in range(len(text))] + [102]
    seq_len = len(tokens)
    max_len = 512
    
    input_ids = np.array([tokens + [0] * (max_len - seq_len)], dtype=np.int64)
    attention_mask = np.array([[1 if i < seq_len else 0 for i in range(max_len)]], dtype=np.int64)
    token_type_ids = np.array([[0] * max_len], dtype=np.int64)
    
    # CPU 推理
    start = time.time()
    output = session.run(
        None,
        {
            'input_ids': input_ids,
            'attention_mask': attention_mask,
            'token_type_ids': token_type_ids,
        }
    )
    cpu_time = (time.time() - start) * 1000
    
    print(f'   ⏱️  推理时间：{cpu_time:.2f}ms')
    print(f'   📊 输出形状：{output[1].shape}')  # sentence_embedding
    results.append({'text': text, 'cpu_time': cpu_time})
    print('')

# 性能总结
print('📊 性能总结')
print('=' * 50)
avg_time = sum(r['cpu_time'] for r in results) / len(results)
print(f'平均推理时间：{avg_time:.2f}ms/条')
print(f'总测试数：{len(results)}')
print('=' * 50)

print('\n✅ CPU 推理测试成功！\n')
print('💡 提示：要启用 GPU 加速，需要安装 cuDNN 9')
print('   参考：https://onnxruntime.ai/docs/execution-providers/CUDA-ExecutionProvider.html\n')
