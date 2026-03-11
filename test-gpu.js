#!/usr/bin/env node
/**
 * 测试 GPU 和模型是否正常工作
 */

import { fileURLToPath } from 'url';
import { dirname, join } from 'path';
import { existsSync } from 'fs';

const __filename = fileURLToPath(import.meta.url);
const __dirname = dirname(__filename);

// 测试模型文件
const modelPath = join(process.env.HOME || '', 'models/embedding/bge-small-zh-v1.5-onnx');
const modelFile = join(modelPath, 'model.onnx');

console.log('🧪 测试 GPU 和模型配置\n');
console.log('📁 模型路径:', modelPath);
console.log('📄 模型文件:', modelFile);

if (existsSync(modelFile)) {
  const size = await import('fs').then(fs => fs.statSync(modelFile).size / 1024 / 1024);
  console.log('✅ 模型文件存在，大小:', size.toFixed(2), 'MB');
} else {
  console.log('❌ 模型文件不存在');
  process.exit(1);
}

// 测试 onnxruntime-node
try {
  const ort = await import('onnxruntime-node');
  console.log('\n✅ onnxruntime-node 已安装');
  console.log('   尝试创建 InferenceSession...');
  
  const session = await ort.InferenceSession.create(modelFile, {
    executionProviders: [
      {
        name: 'CUDAExecutionProvider',
        device_id: 0,
      },
      'CPUExecutionProvider',
    ],
  });
  
  console.log('✅ InferenceSession 创建成功');
  console.log('📊 使用的执行提供者:', session.nodeNames?.join(', ') || '未知');
  
  if (session.nodeNames?.some(name => name.includes('CUDA'))) {
    console.log('🎮 ✅ GPU (CUDA) 已启用！');
  } else {
    console.log('⚠️  GPU 未启用，使用 CPU');
    console.log('💡 提示：确保已安装 NVIDIA 驱动和 CUDA');
  }
  
} catch (error) {
  console.log('\n⚠️  onnxruntime-node 测试失败:', error.message);
  console.log('💡 提示：onnxruntime-node 可能未正确安装，但 CPU 版本仍可工作');
}

console.log('\n✅ 测试完成！');
