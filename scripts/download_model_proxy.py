#!/usr/bin/env python3
"""下载 BGE 中文嵌入模型 ONNX 文件（使用本地代理）- 正确版本"""

import os
import sys

# 设置代理
os.environ['HTTP_PROXY'] = 'http://127.0.0.1:7897'
os.environ['HTTPS_PROXY'] = 'http://127.0.0.1:7897'
os.environ['HF_ENDPOINT'] = 'https://huggingface.co'

from huggingface_hub import snapshot_download

# 使用有 ONNX 的版本
model_id = "BAAI/bge-small-zh-v1.5"
local_dir = os.path.expanduser("~/models/embedding/bge-small-zh-v1.5")

print(f"🚀 下载 BGE 中文嵌入模型：{model_id}")
print(f"📡 使用代理：http://127.0.0.1:7897")
print(f"📁 保存位置：{local_dir}")
print("")

try:
    # 下载整个模型仓库
    print("开始下载...")
    snapshot_download(
        repo_id=model_id,
        local_dir=local_dir,
    )
    
    # 验证文件
    import glob
    onnx_files = glob.glob(os.path.join(local_dir, "**/*.onnx"), recursive=True)
    
    if onnx_files:
        print("")
        print("✅ 模型下载完成！")
        for f in onnx_files:
            size = os.path.getsize(f) / (1024 * 1024)
            print(f"📊 {os.path.basename(f)}: {size:.2f} MB")
        print(f"📁 模型位置：{local_dir}")
    else:
        # 检查文件结构
        print("")
        print("⚠️  该模型可能没有 ONNX 格式，检查下载的文件:")
        for root, dirs, files in os.walk(local_dir):
            for f in files:
                filepath = os.path.join(root, f)
                size = os.path.getsize(filepath) / 1024
                print(f"  {filepath.replace(local_dir, '')}: {size:.1f} KB")
        
        print("")
        print("💡 尝试下载 ONNX 版本：BAAI/bge-small-zh-v1.5-onnx")
        print("")
        
        # 尝试下载 ONNX 版本
        onnx_model_id = "BAAI/bge-small-zh-v1.5"
        onnx_dir = os.path.expanduser("~/models/embedding/bge-small-zh-v1.5-onnx")
        
        print(f"下载 ONNX 版本：{onnx_model_id}")
        snapshot_download(
            repo_id=onnx_model_id,
            local_dir=onnx_dir,
            allow_patterns=["**/*.onnx", "*.json"],
        )
        
        onnx_files = glob.glob(os.path.join(onnx_dir, "**/*.onnx"), recursive=True)
        if onnx_files:
            print("")
            print("✅ ONNX 模型下载完成！")
            for f in onnx_files:
                size = os.path.getsize(f) / (1024 * 1024)
                print(f"📊 {os.path.basename(f)}: {size:.2f} MB")
            print(f"📁 模型位置：{onnx_dir}")
        
    print("")
    print("下一步:")
    print("1. cd ~/Documents/openclaw-plugin-gen")
    print("2. npm install --ignore-optional")
    print("3. (可选) npm install onnxruntime-node  # 启用 GPU 加速")
    print("4. npm run build")
        
except Exception as e:
    print(f"❌ 下载失败：{e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)
