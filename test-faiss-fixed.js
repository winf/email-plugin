#!/usr/bin/env node
/**
 * 测试修复后的 faiss-node
 */

console.log('🧪 测试 faiss-node (修复版)\n');

const faiss = await import('faiss-node');
console.log('✅ faiss-node 已加载');

const IndexFlatIP = faiss.default.IndexFlatIP;
const dimension = 512;

console.log(`📊 创建索引 (维度：${dimension})...`);
const index = new IndexFlatIP(dimension);
console.log('✅ 索引创建成功');

console.log('📊 添加测试向量...');
const vector = Array(dimension).fill(0.1);
index.add(vector);
console.log(`✅ 添加成功 (总数：${index.ntotal})`);

console.log('📊 测试搜索...');
const queryVector = Array(dimension).fill(0.1);
const result = index.search(queryVector, 1);
console.log('✅ 搜索成功');
console.log('   结果:', result);

console.log('\n✅ faiss-node 工作正常！\n');
