#!/usr/bin/env node
/**
 * 完整的 GPU 推理测试 - BGE 中文嵌入模型
 * 测试内容：
 * 1. 加载 ONNX 模型
 * 2. GPU vs CPU 推理
 * 3. 性能对比
 */

import ort from 'onnxruntime-node';
import { readFile } from 'fs/promises';
import { existsSync } from 'fs';
import path from 'path';

// 配置
const MODEL_PATH = '/home/xiexun/models/embedding/bge-small-zh-v1.5-onnx/onnx/model.onnx';
const MODEL_DIM = 512;

console.log('🧪 BGE 模型完整 GPU 推理测试\n');
console.log('📦 模型：BAAI/bge-small-zh-v1.5 (ONNX)');
console.log('📊 维度：', MODEL_DIM);
console.log('🎮 GPU: RTX 2070 8GB\n');

// 测试文本
const testTexts = [
  '你好，世界',
  '这是一个中文嵌入模型测试',
  'GPU 加速真快',
  'OpenClaw 邮箱插件',
  '风筝是个好名字',
];

// 简单的 tokenizer（字符级，仅用于测试）
function simpleTokenize(text) {
  // 实际应该使用 BERT tokenizer，这里简化处理
  const ids = [];
  for (let i = 0; i < text.length; i++) {
    const code = text.charCodeAt(i);
    ids.push(code % 1000); // 简化：映射到 0-999
  }
  // 添加 [CLS] 和 [SEP]
  return [101, ...ids, 102];
}

// 创建伪输入（模拟 tokenized 输入）
function createInput(text) {
  const tokens = simpleTokenize(text);
  const inputIds = new Int64Array(512).fill(0);
  const attentionMask = new Float32Array(512).fill(0);
  
  for (let i = 0; i < tokens.length; i++) {
    inputIds[i] = BigInt(tokens[i]);
    attentionMask[i] = 1.0;
  }
  
  return {
    'input_ids': inputIds,
    'attention_mask': attentionMask,
  };
}

async function runTest() {
  // 1. 检查模型文件
  console.log('📁 检查模型文件...');
  if (!existsSync(MODEL_PATH)) {
    console.log('❌ 模型文件不存在:', MODEL_PATH);
    process.exit(1);
  }
  const modelSize = (await import('fs')).statSync(MODEL_PATH).size / 1024 / 1024;
  console.log(`✅ 模型存在，大小：${modelSize.toFixed(2)} MB\n`);

  // 2. 创建 CPU 会话
  console.log('📊 创建 CPU 会话...');
  let cpuSession;
  try {
    cpuSession = await ort.InferenceSession.create(MODEL_PATH, {
      executionProviders: ['CPUExecutionProvider'],
    });
    console.log('✅ CPU 会话创建成功\n');
  } catch (error) {
    console.log('⚠️  CPU 会话创建失败:', error.message);
    console.log('   继续测试 GPU...\n');
  }

  // 3. 创建 GPU 会话
  console.log('🎮 创建 GPU 会话...');
  let gpuSession;
  try {
    gpuSession = await ort.InferenceSession.create(MODEL_PATH, {
      executionProviders: [
        {
          name: 'CUDAExecutionProvider',
          device_id: 0,
        },
        'CPUExecutionProvider',
      ],
    });
    console.log('✅ GPU 会话创建成功\n');
  } catch (error) {
    console.log('❌ GPU 会话创建失败:', error.message);
    console.log('💡 可能原因：CUDA 驱动问题或显存不足\n');
  }

  if (!cpuSession && !gpuSession) {
    console.log('❌ 无法创建任何会话，测试终止');
    process.exit(1);
  }

  // 4. 推理测试
  console.log('🚀 开始推理测试...\n');
  
  const results = [];
  
  for (const text of testTexts) {
    console.log(`📝 测试文本："${text}"`);
    const input = createInput(text);
    
    // CPU 推理
    if (cpuSession) {
      const cpuStart = Date.now();
      try {
        const cpuOutput = await cpuSession.run(input);
        const cpuTime = Date.now() - cpuStart;
        const outputData = cpuOutput.last_hidden_state.data;
        console.log(`   CPU: ${cpuTime}ms, 输出维度：${outputData.length}`);
        results.push({ text, cpuTime, gpuTime: null });
      } catch (error) {
        console.log(`   CPU: 失败 - ${error.message}`);
      }
    }
    
    // GPU 推理
    if (gpuSession) {
      const gpuStart = Date.now();
      try {
        const gpuOutput = await gpuSession.run(input);
        const gpuTime = Date.now() - gpuStart;
        const outputData = gpuOutput.last_hidden_state.data;
        console.log(`   GPU: ${gpuTime}ms, 输出维度：${outputData.length}`);
        
        if (results.find(r => r.text === text)) {
          results.find(r => r.text === text).gpuTime = gpuTime;
        } else {
          results.push({ text, cpuTime: null, gpuTime });
        }
      } catch (error) {
        console.log(`   GPU: 失败 - ${error.message}`);
      }
    }
    
    console.log('');
  }

  // 5. 性能总结
  console.log('📊 性能总结\n');
  console.log('文本\t\t\tCPU (ms)\tGPU (ms)\t加速比');
  console.log('─'.repeat(60));
  
  let totalCpu = 0, totalGpu = 0, cpuCount = 0, gpuCount = 0;
  
  for (const r of results) {
    const speedup = r.cpuTime && r.gpuTime ? (r.cpuTime / r.gpuTime).toFixed(2) : '-';
    console.log(`${r.text.padEnd(20)}\t${r.cpuTime || '-'}\t\t${r.gpuTime || '-'}\t\t${speedup}`);
    
    if (r.cpuTime) { totalCpu += r.cpuTime; cpuCount++; }
    if (r.gpuTime) { totalGpu += r.gpuTime; gpuCount++; }
  }
  
  console.log('─'.repeat(60));
  if (cpuCount > 0) console.log(`平均\t\t\t${(totalCpu / cpuCount).toFixed(2)}\t\t${gpuCount > 0 ? (totalGpu / gpuCount).toFixed(2) : '-'}\t\t${gpuCount > 0 && cpuCount > 0 ? (totalCpu / totalGpu).toFixed(2) : '-'}`);
  
  console.log('\n✅ 测试完成！\n');
  
  // 6. 结论
  if (gpuSession && cpuSession && gpuCount > 0 && cpuCount > 0) {
    const avgSpeedup = totalCpu / totalGpu;
    if (avgSpeedup > 1.5) {
      console.log('🎉 GPU 加速效果显著！');
    } else if (avgSpeedup > 1) {
      console.log('👍 GPU 略有加速');
    } else {
      console.log('⚠️  GPU 加速不明显，可能是小模型 overhead 较大');
    }
  } else if (gpuSession) {
    console.log('✅ GPU 可用，但未进行 CPU 对比');
  } else if (cpuSession) {
    console.log('✅ CPU 模式工作正常');
  }
}

runTest().catch(console.error);
