#!/bin/bash
# 下载 GPU 加速的嵌入模型

set -e

MODEL_DIR="$HOME/models/embedding/bge-small-zh-v1.5"
echo "🚀 下载 BGE 中文嵌入模型到 $MODEL_DIR..."

# 创建目录
mkdir -p "$MODEL_DIR/onnx"

# 检查 pip 和 huggingface-cli
if command -v pip3 &> /dev/null || command -v pip &> /dev/null; then
    echo "📦 检查 huggingface_hub..."
    
    if ! command -v huggingface-cli &> /dev/null; then
        echo "安装 huggingface_hub..."
        pip3 install huggingface_hub || pip install huggingface_hub
    fi
    
    echo "📦 使用 huggingface-cli 下载 (自动选择最快镜像)..."
    huggingface-cli download BAAI/bge-small-zh-v1.5 \
        --local-dir "$MODEL_DIR" \
        --include "onnx/model_optimized.onnx" \
        --include "onnx/model_quantized.onnx" \
        --include "tokenizer.json" \
        --include "config.json"
    
    echo ""
    echo "✅ 模型下载完成！"
    
elif command -v wget &> /dev/null; then
    echo "⚠️  使用 wget 从 HuggingFace 官方下载..."
    
    # 尝试多个镜像源
    MIRRORS=(
        "https://huggingface.co/BAAI/bge-small-zh-v1.5/resolve/main/onnx/model_optimized.onnx"
        "https://hf-mirror.com/BAAI/bge-small-zh-v1.5/resolve/main/onnx/model_optimized.onnx"
    )
    
    DOWNLOADED=false
    for MIRROR in "${MIRRORS[@]}"; do
        echo "尝试从 $MIRROR 下载..."
        if wget -O "$MODEL_DIR/onnx/model_optimized.onnx" "$MIRROR" 2>/dev/null; then
            echo "✅ 下载成功！"
            DOWNLOADED=true
            break
        fi
        echo "❌ 失败，尝试下一个..."
    done
    
    if [ "$DOWNLOADED" = false ]; then
        echo ""
        echo "❌ 所有镜像源都失败"
        echo "请手动安装 huggingface_hub:"
        echo "   pip3 install huggingface_hub"
        exit 1
    fi
    
    # 下载其他文件
    wget -O "$MODEL_DIR/tokenizer.json" \
        "https://huggingface.co/BAAI/bge-small-zh-v1.5/resolve/main/tokenizer.json" || true
    wget -O "$MODEL_DIR/config.json" \
        "https://huggingface.co/BAAI/bge-small-zh-v1.5/resolve/main/config.json" || true
else
    echo "❌ 未找到 wget 或 pip，无法下载模型"
    exit 1
fi

echo ""
echo "📁 模型位置：$MODEL_DIR"
if [ -f "$MODEL_DIR/onnx/model_optimized.onnx" ]; then
    SIZE=$(du -h "$MODEL_DIR/onnx/model_optimized.onnx" | cut -f1)
    echo "📊 文件大小：$SIZE"
    echo "✅ 模型文件验证通过！"
fi
echo ""
echo "下一步："
echo "1. cd ~/Documents/openclaw-plugin-gen"
echo "2. npm install --ignore-optional"
echo "3. (可选) npm install onnxruntime-node  # 启用 GPU 加速"
echo "4. npm run build"
echo ""
echo "💡 模型路径：~/models/embedding/bge-small-zh-v1.5"
