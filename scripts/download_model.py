#!/usr/bin/env python3
"""下载 BGE 中文嵌入模型 ONNX 文件（使用 hf-mirror 镜像）"""

import os
import sys

# 设置镜像环境变量
os.environ['HF_ENDPOINT'] = 'https://hf-mirror.com'

from huggingface_hub import hf_hub_download

model_id = "BAAI/bge-small-zh-v1.5"
local_dir = os.path.expanduser("~/models/embedding/bge-small-zh-v1.5")
onnx_dir = os.path.join(local_dir, "onnx")

# 创建目录
os.makedirs(onnx_dir, exist_ok=True)

print(f"🚀 下载 BGE 中文嵌入模型 ONNX: {model_id}")
print(f"📡 使用镜像：hf-mirror.com")
print(f"📁 保存位置：{local_dir}")
print("")

try:
    # 下载优化的 ONNX 模型
    print("下载 model_optimized.onnx (约 90MB)...")
    model_path = hf_hub_download(
        repo_id=model_id,
        filename="onnx/model_optimized.onnx",
        local_dir=local_dir,
        local_dir_use_symlinks=False,
    )
    
    # 验证文件
    if os.path.exists(model_path):
        size = os.path.getsize(model_path) / (1024 * 1024)  # MB
        print("")
        print("✅ 模型下载完成！")
        print(f"📊 文件大小：{size:.2f} MB")
        print(f"📁 模型位置：{local_dir}")
        print("")
        
        # 下载其他文件
        print("下载配置文件...")
        try:
            hf_hub_download(repo_id=model_id, filename="tokenizer.json", local_dir=local_dir, local_dir_use_symlinks=False)
            hf_hub_download(repo_id=model_id, filename="config.json", local_dir=local_dir, local_dir_use_symlinks=False)
            print("✅ 配置文件下载完成")
        except Exception as e:
            print(f"⚠️ 配置文件下载失败：{e}")
        
        print("")
        print("下一步:")
        print("1. cd ~/Documents/openclaw-plugin-gen")
        print("2. npm install --ignore-optional")
        print("3. (可选) npm install onnxruntime-node  # 启用 GPU 加速")
        print("4. npm run build")
    else:
        print("❌ 模型文件不存在")
        sys.exit(1)
        
except Exception as e:
    print(f"❌ 下载失败：{e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)
