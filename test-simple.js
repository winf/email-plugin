#!/usr/bin/env node
/**
 * 简单测试 GPU 和 FAISS
 */

console.log('🧪 简单 GPU/FAISS 测试\n');

// 1. 测试 faiss-node
console.log('📊 测试 faiss-node...');
try {
  const faiss = await import('faiss-node');
  console.log('✅ faiss-node 已加载');
  console.log('   可用类:', Object.keys(faiss).join(', '));
  
  // 创建索引
  const IndexFlatIP = faiss.IndexFlatIP;
  const dimension = 512;
  const index = new IndexFlatIP(dimension);
  console.log(`✅ 索引创建成功 (维度: ${dimension})`);
  
  // 添加向量
  const vector = new Float32Array(dimension).fill(0.1);
  index.add(vector);
  console.log(`✅ 向量添加成功 (总数: ${index.ntotal})`);
  
} catch (error) {
  console.log('❌ faiss-node 失败:', error.message);
}

// 2. 测试 onnxruntime-node
console.log('\n📊 测试 onnxruntime-node...');
try {
  const ort = await import('onnxruntime-node');
  console.log('✅ onnxruntime-node 已加载');
  console.log('   版本:', ort.version || 'unknown');
} catch (error) {
  console.log('❌ onnxruntime-node 未安装');
  console.log('   错误:', error.message);
  console.log('\n💡 解决方案:');
  console.log('   npm install onnxruntime-node --force');
  console.log('   或者使用 Xenova Transformers');
}

// 3. 检查模型文件
console.log('\n📊 检查模型文件...');
const { existsSync } = await import('fs');
const modelPath = '/home/xiexun/models/embedding/bge-small-zh-v1.5-onnx/onnx/model_quantized.onnx';
if (existsSync(modelPath)) {
  const { statSync } = await import('fs');
  const size = statSync(modelPath).size / 1024 / 1024;
  console.log('✅ 模型文件存在');
  console.log('   路径:', modelPath);
  console.log('   大小:', size.toFixed(2), 'MB');
} else {
  console.log('❌ 模型文件不存在');
}

console.log('\n✅ 测试完成！\n');
