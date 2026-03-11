#!/usr/bin/env node
/**
 * 下载正确版本的 CUDA 包 (1.24.3)
 */

import https from 'https';
import fs from 'fs';
import path from 'path';
import { execSync } from 'child_process';
import { fileURLToPath } from 'url';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);

const BIN_FOLDER = path.join(__dirname, 'node_modules/onnxruntime-node/bin/napi-v6/linux/x64');
const PACKAGE_NAME = 'Microsoft.ML.OnnxRuntime.Gpu.Linux';
const VERSION = '1.24.3'; // 匹配 onnxruntime-node 版本

console.log('🚀 下载 ONNX Runtime CUDA 包 v' + VERSION + '...\n');
console.log('📁 目标文件夹:', BIN_FOLDER);

// 创建目标文件夹
fs.mkdirSync(BIN_FOLDER, { recursive: true });

// 使用官方 NuGet feed
const packageUrl = `https://api.nuget.org/v3-flatcontainer/${PACKAGE_NAME.toLowerCase()}/${VERSION}/${PACKAGE_NAME.toLowerCase()}.${VERSION}.nupkg`;

console.log('📡 下载 URL:', packageUrl);
console.log('⏳ 开始下载...\n');

// 下载文件
const tempFile = path.join('/tmp', `${PACKAGE_NAME}.${VERSION}.nupkg`);

https.get(packageUrl, { followAllRedirects: true }, (res) => {
  downloadCallback(res);
}).on('error', onError);

function downloadCallback(res) {
  // 处理重定向
  if (res.statusCode === 302 || res.statusCode === 301 || res.statusCode === 303) {
    console.log('📍 重定向到:', res.headers.location);
    https.get(res.headers.location, { followAllRedirects: true }, downloadCallback).on('error', onError);
    return;
  }

  if (res.statusCode !== 200) {
    console.error('❌ 下载失败，HTTP 状态码:', res.statusCode);
    if (res.statusCode === 404) {
      console.log('\n💡 提示：该版本可能在官方 NuGet feed 上不存在');
      console.log('   尝试使用 nightly feed 或降低版本');
    }
    process.exit(1);
  }

  const totalSize = parseInt(res.headers['content-length'], 10);
  console.log('📊 文件大小:', (totalSize / 1024 / 1024).toFixed(2), 'MB');

  let downloadedSize = 0;
  const file = fs.createWriteStream(tempFile);

  res.on('data', (chunk) => {
    downloadedSize += chunk.length;
    const percent = ((downloadedSize / totalSize) * 100).toFixed(1);
    process.stdout.write(`\r⏳ 下载进度：${percent}%`);
  });

  res.pipe(file);

  file.on('finish', () => {
    file.close();
    console.log('\n✅ 下载完成！');
    console.log('📁 临时文件:', tempFile);
    
    // 解压 nupkg (zip 格式)
    console.log('\n📦 解压文件...');
    try {
      execSync(`unzip -o ${tempFile} -d ${BIN_FOLDER}`, { stdio: 'inherit' });
      console.log('✅ 解压完成！');
      
      // 清理临时文件
      fs.unlinkSync(tempFile);
      console.log('🧹 已清理临时文件');
      
      // 列出生成的文件
      console.log('\n📄 生成的文件:');
      const files = fs.readdirSync(BIN_FOLDER);
      files.forEach(f => {
        const stat = fs.statSync(path.join(BIN_FOLDER, f));
        if (stat.isDirectory()) return;
        console.log(`   ${f}: ${(stat.size / 1024 / 1024).toFixed(2)} MB`);
      });
      
      console.log('\n✅ CUDA 包 v' + VERSION + ' 安装完成！\n');
    } catch (error) {
      console.error('❌ 解压失败:', error.message);
      process.exit(1);
    }
  });
}

function onError(error) {
  console.error('❌ 下载错误:', error.message);
  process.exit(1);
}
