#!/usr/bin/env python3
"""下载 BGE 中文嵌入模型 ONNX 版本（使用本地代理）"""

import os
import sys

# 设置代理
os.environ['HTTP_PROXY'] = 'http://127.0.0.1:7897'
os.environ['HTTPS_PROXY'] = 'http://127.0.0.1:7897'

from huggingface_hub import snapshot_download

# ONNX 版本的模型 ID
model_id = "onnx-community/bge-small-zh-v1.5-ONNX"
local_dir = os.path.expanduser("~/models/embedding/bge-small-zh-v1.5-onnx")

print(f"🚀 下载 BGE 中文嵌入模型 ONNX 版本")
print(f"📦 模型：{model_id}")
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
        print("✅ ONNX 模型下载完成！")
        for f in onnx_files:
            size = os.path.getsize(f) / (1024 * 1024)
            print(f"📊 {os.path.basename(f)}: {size:.2f} MB")
        print(f"📁 模型位置：{local_dir}")
        print("")
        print("下一步:")
        print("1. cd ~/Documents/openclaw-plugin-gen")
        print("2. npm install --ignore-optional")
        print("3. (可选) npm install onnxruntime-node  # 启用 GPU 加速")
        print("4. npm run build")
        print("")
        print("💡 模型路径：~/models/embedding/bge-small-zh-v1.5-onnx")
    else:
        print("❌ 未找到 ONNX 文件")
        sys.exit(1)
        
except Exception as e:
    print(f"❌ 下载失败：{e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)
