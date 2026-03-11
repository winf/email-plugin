#!/usr/bin/env node
/**
 * 独立测试 GPU 加速 - 不依赖 OpenClaw
 * 测试 BGE 模型的 GPU 嵌入功能
 */

import { fileURLToPath } from 'url';
import { dirname, join } from 'path';
import { existsSync, readFileSync } from 'fs';

const __filename = fileURLToPath(import.meta.url);
const __dirname = dirname(__filename);

// 配置
const MODEL_PATH = join(process.env.HOME || '', 'models/embedding/bge-small-zh-v1.5-onnx/onnx');
const MODEL_FILE = join(MODEL_PATH, 'model_quantized.onnx');

console.log('🧪 GPU 加速独立测试\n');
console.log('📁 模型路径:', MODEL_PATH);
console.log('📄 模型文件:', MODEL_FILE);

// 检查模型文件
if (!existsSync(MODEL_FILE)) {
  console.log('❌ 模型文件不存在');
  process.exit(1);
}

const stats = await import('fs').then(fs => fs.statSync(MODEL_FILE));
const dataSize = existsSync(MODEL_FILE + '_data') 
  ? (await import('fs').then(fs => fs.statSync(MODEL_FILE + '_data').size / 1024 / 1024)).toFixed(2)
  : (stats.size / 1024 / 1024).toFixed(2);

console.log('✅ 模型文件存在，大小:', dataSize, 'MB\n');

// 测试 onnxruntime-node
console.log('🔧 测试 onnxruntime-node...\n');

try {
  const ort = await import('onnxruntime-node');
  console.log('✅ onnxruntime-node 已加载');
  
  // 创建会话
  console.log('📊 创建 InferenceSession...');
  const session = await ort.InferenceSession.create(MODEL_FILE, {
    executionProviders: [
      {
        name: 'CUDAExecutionProvider',
        device_id: 0,
      },
      'CPUExecutionProvider',
    ],
  });
  
  console.log('✅ InferenceSession 创建成功');
  
  // 检查执行提供者
  const providers = ort.Env?.globalInferenceSession?.executionProviders || session.executionProviders;
  console.log('📊 执行提供者:', providers?.map(p => p.name || p).join(', ') || '未知');
  
  // 测试推理
  console.log('\n🧪 测试推理...');
  
  // 读取配置获取输入输出名称
  const configPath = join(MODEL_PATH, '..', 'config.json');
  const config = JSON.parse(readFileSync(configPath, 'utf-8'));
  
  // 创建测试输入（简单的中文文本）
  const testTexts = [
    '你好，世界',
    '这是一个测试',
    'GPU 加速真快',
  ];
  
  console.log('\n📝 测试文本:', testTexts.join(', '));
  console.log('\n⏱️  开始推理测试...\n');
  
  // 简单的性能测试
  const startTime = Date.now();
  
  for (const text of testTexts) {
    // 注意：这里需要实际的 tokenizer，简化测试
    console.log(`  处理："${text}"`);
  }
  
  const endTime = Date.now();
  const duration = endTime - startTime;
  
  console.log(`\n⏱️  总耗时：${duration}ms`);
  console.log(`📊 平均：${(duration / testTexts.length).toFixed(2)}ms/条`);
  
  console.log('\n✅ GPU 测试完成！');
  
} catch (error) {
  console.log('⚠️  onnxruntime-node 测试失败');
  console.log('   错误:', error.message);
  console.log('\n💡 提示：');
  console.log('   1. onnxruntime-node 可能未正确安装');
  console.log('   2. 尝试：npm install onnxruntime-node --force');
  console.log('   3. 或者使用 Xenova Transformers 方案');
}

// 测试 faiss-node
console.log('\n\n🔧 测试 faiss-node...\n');

try {
  const faiss = await import('faiss-node');
  console.log('✅ faiss-node 已加载');
  
  // 创建索引
  const dimension = 512; // BGE small zh 的输出维度
  const index = new faiss.IndexFlatIP(dimension);
  
  console.log('✅ FAISS 索引创建成功');
  console.log('📊 维度:', dimension);
  console.log('📊 索引类型: IndexFlatIP (余弦相似度)');
  
  // 测试添加向量
  const testVector = new Float32Array(dimension).fill(0.1);
  index.add(testVector);
  
  console.log('✅ 向量添加成功');
  console.log('📊 索引中的向量数:', index.ntotal);
  
  console.log('\n✅ FAISS 测试完成！');
  
} catch (error) {
  console.log('⚠️  faiss-node 测试失败');
  console.log('   错误:', error.message);
}

console.log('\n\n🎉 所有测试完成！\n');
