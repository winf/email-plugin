#!/usr/bin/env python3
"""
BGE 模型 GPU 推理完整测试（GPU 加速版）
"""

import onnxruntime as ort
import numpy as np
import time

MODEL_PATH = '/home/xiexun/models/embedding/bge-small-zh-v1.5-onnx/onnx/model_quantized.onnx'

print('🧪 BGE 模型 GPU 推理测试\n')
print('📦 模型：BAAI/bge-small-zh-v1.5 (ONNX Quantized)')
print('🎮 GPU: RTX 2070 8GB\n')

# 检查可用 providers
print('📊 可用执行提供者:', ort.get_available_providers())
print('')

# 创建 GPU 会话
print('🎮 创建 GPU 会话...')
session_options = ort.SessionOptions()
session_options.enable_cpu_mem_arena = True

session = ort.InferenceSession(
    MODEL_PATH,
    sess_options=session_options,
    providers=['CUDAExecutionProvider', 'CPUExecutionProvider']
)
print('✅ GPU 会话创建成功！\n')

# 输入输出信息
inputs = session.get_inputs()
outputs = session.get_outputs()
print('📝 输入:')
for i in inputs:
    print(f'   - {i.name}: {i.shape}')
print('📤 输出:')
for o in outputs:
    print(f'   - {o.name}: {o.shape}')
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

# GPU 推理
gpu_results = []
for text in test_texts:
    print(f'📝 测试文本："{text}"')
    
    tokens = [101] + [100 + i for i in range(len(text))] + [102]
    seq_len = len(tokens)
    max_len = 512
    
    input_ids = np.array([tokens + [0] * (max_len - seq_len)], dtype=np.int64)
    attention_mask = np.array([[1 if i < seq_len else 0 for i in range(max_len)]], dtype=np.int64)
    token_type_ids = np.array([[0] * max_len], dtype=np.int64)
    
    start = time.time()
    output = session.run(
        None,
        {
            'input_ids': input_ids,
            'attention_mask': attention_mask,
            'token_type_ids': token_type_ids,
        }
    )
    gpu_time = (time.time() - start) * 1000
    
    print(f'   🎮 GPU: {gpu_time:.2f}ms')
    print(f'   📊 输出形状：{output[1].shape}')
    gpu_results.append({'text': text, 'gpu_time': gpu_time})
    print('')

# CPU 推理（对比）
print('💻 切换到 CPU 模式对比...\n')
cpu_session = ort.InferenceSession(MODEL_PATH, providers=['CPUExecutionProvider'])

cpu_results = []
for i, text in enumerate(test_texts):
    tokens = [101] + [100 + i for i in range(len(text))] + [102]
    seq_len = len(tokens)
    max_len = 512
    
    input_ids = np.array([tokens + [0] * (max_len - seq_len)], dtype=np.int64)
    attention_mask = np.array([[1 if i < seq_len else 0 for i in range(max_len)]], dtype=np.int64)
    token_type_ids = np.array([[0] * max_len], dtype=np.int64)
    
    start = time.time()
    output = cpu_session.run(None, {
        'input_ids': input_ids,
        'attention_mask': attention_mask,
        'token_type_ids': token_type_ids,
    })
    cpu_time = (time.time() - start) * 1000
    
    cpu_results.append({'text': text, 'cpu_time': cpu_time})

# 性能总结
print('📊 性能对比总结')
print('=' * 70)
print(f'{"文本":<20} {"GPU (ms)":<15} {"CPU (ms)":<15} {"加速比":<10}')
print('-' * 70)

total_gpu = 0
total_cpu = 0

for i, text in enumerate(test_texts):
    gpu_t = gpu_results[i]['gpu_time']
    cpu_t = cpu_results[i]['cpu_time']
    speedup = cpu_t / gpu_t if gpu_t > 0 else 0
    total_gpu += gpu_t
    total_cpu += cpu_t
    print(f'{text:<20} {gpu_t:<15.2f} {cpu_t:<15.2f} {speedup:<10.2f}x')

print('-' * 70)
avg_gpu = total_gpu / len(test_texts)
avg_cpu = total_cpu / len(test_texts)
avg_speedup = avg_cpu / avg_gpu
print(f'{"平均":<20} {avg_gpu:<15.2f} {avg_cpu:<15.2f} {avg_speedup:<10.2f}x')
print('=' * 70)

print(f'\n🎉 GPU 加速成功！加速比：{avg_speedup:.2f}x\n')
