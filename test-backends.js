#!/usr/bin/env node
/**
 * 检查支持的 backend
 */

import ort from 'onnxruntime-node';

console.log('🔍 检查支持的 backend\n');

try {
  const backends = ort.listSupportedBackends?.() || [];
  console.log('支持的 backend:', JSON.stringify(backends, null, 2));
} catch (e) {
  console.log('❌ 错误:', e.message);
  console.log('   stack:', e.stack);
}

console.log('\n✅ 完成\n');
