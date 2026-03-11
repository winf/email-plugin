#!/usr/bin/env node
/**
 * 设置环境变量后测试 GPU
 */

import { spawn } from 'child_process';
import path from 'path';

const BIN_PATH = path.join(process.cwd(), 'node_modules/onnxruntime-node/bin/napi-v6/linux/x64');

// 设置环境变量
const env = {
  ...process.env,
  LD_LIBRARY_PATH: `${BIN_PATH}:${process.env.LD_LIBRARY_PATH || ''}`,
};

console.log('🧪 设置 LD_LIBRARY_PATH 后测试 GPU\n');
console.log('📁 BIN_PATH:', BIN_PATH);
console.log('🔧 LD_LIBRARY_PATH:', env.LD_LIBRARY_PATH);

// 运行测试脚本
const child = spawn('node', ['test-simple-ort.js'], {
  env,
  cwd: process.cwd(),
  stdio: 'inherit',
});

child.on('close', (code) => {
  console.log('\n✅ 子进程退出码:', code);
});
