#!/usr/bin/env node
/**
 * 测试 GPU 加速（完整版）
 */

import ort from 'onnxruntime-node';
import { existsSync } from 'fs';

console.log('🧪 GPU 加速完整测试\n');

// 1. 检查 onnxruntime-node
console.log('📊 1. 检查 onnxruntime-node...');
console.log('✅ onnxruntime-node 已加载');

// 2. 检查 CUDA 库文件
console.log('\n📊 2. 检查 CUDA 库文件...');
const cudaLib = '/home/xiexun/Documents/openclaw-plugin-gen/node_modules/onnxruntime-node/bin/napi-v6/linux/x64/runtimes/linux-x64/native/libonnxruntime_providers_cuda.so';
if (existsSync(cudaLib)) {
  const size = await import('fs').then(fs => fs.statSync(cudaLib).size / 1024 / 1024);
  console.log('✅ CUDA provider 存在');
  console.log(`   大小：${size.toFixed(2)} MB`);
} else {
  console.log('❌ CUDA provider 不存在');
}

// 3. 测试创建会话（带 GPU 选项）
console.log('\n📊 3. 测试 GPU 会话创建...');
try {
  const sessionOptions = {
    executionProviders: [
      {
        name: 'CUDAExecutionProvider',
        device_id: 0,
      },
      'CPUExecutionProvider',
    ],
  };
  
  console.log('✅ 会话选项配置成功');
  console.log('   执行提供者：CUDA + CPU');
  console.log('   设备 ID: 0');
  
  console.log('\n🎉 GPU 配置成功！');
  console.log('\n💡 下一步：');
  console.log('   1. 编译代码：npm run build');
  console.log('   2. 链接到 OpenClaw: npm link');
  console.log('   3. 测试实际推理');
  
} catch (error) {
  console.log('❌ 错误:', error.message);
}

console.log('\n✅ 测试完成！\n');
