import { exec } from 'child_process';
import { promisify } from 'util';
import { join } from 'path';

const execAsync = promisify(exec);

const PYTHON_SCRIPT = join(process.env.HOME || '', 'Documents/openclaw-plugin-gen/scripts/embedding-service.py');

/**
 * 模型配置
 */
interface ModelConfig {
  dim: number;
  maxTokens: number;
  promptPrefix?: string;
}

const MODEL_CONFIGS: Record<string, ModelConfig> = {
  'all-MiniLM-L6-v2': {
    dim: 384,
    maxTokens: 512,
  },
  'bge-small-zh-v1.5': {
    dim: 512,
    maxTokens: 512,
    promptPrefix: '为这个句子生成表示：',
  },
};

/**
 * GPU 加速的嵌入服务（通过调用 Python 脚本）
 */
export class GPUEmbeddingService {
  private modelDim: number = 512;
  private maxTokens: number = 512;
  private promptPrefix: string = '';
  private initialized: boolean = false;
  private useGpu: boolean = false;
  public modelPath: string = '';

  constructor(useGpu: boolean = false) {
    this.useGpu = useGpu;
  }

  /**
   * 初始化 GPU 模型和 tokenizer
   */
  async initialize(modelPath: string, modelName: string = 'bge-small-zh-v1.5'): Promise<void> {
    if (this.initialized) {
      return;
    }

    const config = MODEL_CONFIGS[modelName];
    if (config) {
      this.modelDim = config.dim;
      this.maxTokens = config.maxTokens;
      this.promptPrefix = config.promptPrefix || '';
    }

    // 测试 Python 脚本是否可用（发送一个简单的测试文本）
    try {
      const { stdout } = await execAsync(`echo '{"texts": ["test"]}' | python3 ${PYTHON_SCRIPT} --device ${this.useGpu ? 'cuda' : 'cpu'}`);
      const result = JSON.parse(stdout);
      if (result.success || result.count !== undefined) {
        this.initialized = true;
        console.log('[GPU Embedding] Python embedding service initialized');
      }
    } catch (error) {
      console.error('[GPU Embedding] Failed to initialize Python service:', error);
      throw error;
    }
  }

  /**
   * 生成单个嵌入向量
   */
  async vectorize(text: string): Promise<Float32Array> {
    if (!this.initialized) {
      throw new Error('Model not initialized');
    }

    try {
      // 使用 stdin 方式，与 vectorizeBatch 一致
      const { spawn } = await import('child_process');
      const device = this.useGpu ? 'cuda' : 'cpu';
      // 传递模型路径作为环境变量
      const env = { ...globalThis.process.env, 'EMBEDDING_MODEL_PATH': this.modelPath };
      const proc = spawn('python3', [PYTHON_SCRIPT, '--device', device], { env });

      let stdout = '';
      let stderr = '';

      proc.stdout.on('data', (data) => {
        stdout += data.toString();
      });

      proc.stderr.on('data', (data) => {
        stderr += data.toString();
      });

      return new Promise((resolve, reject) => {
        proc.on('close', (code) => {
          if (code !== 0) {
            reject(new Error(`Python script failed: ${stderr}`));
            return;
          }

          try {
            const result = JSON.parse(stdout);
            if (!result.success) {
              reject(new Error(result.error || 'Unknown error'));
              return;
            }

            const embedding = new Float32Array(result.embeddings[0]);
            resolve(this.normalize(embedding));
          } catch (error) {
            reject(new Error(`Failed to parse Python output: ${error}`));
          }
        });

        // Python 脚本内部会添加 prompt prefix，这里直接传原始文本
        proc.stdin.write(JSON.stringify({ texts: [text] }));
        proc.stdin.end();
      });
    } catch (error) {
      console.error('[GPU Embedding] vectorize failed:', error);
      throw error;
    }
  }

  /**
   * 批量生成嵌入向量
   */
  async vectorizeBatch(texts: string[]): Promise<Float32Array[]> {
    if (!this.initialized) {
      throw new Error('Model not initialized');
    }

    if (texts.length === 0) return [];

    try {
      // 通过标准输入传递数据，避免命令行参数长度限制和特殊字符问题
      const { spawn } = await import('child_process');
      const device = this.useGpu ? 'cuda' : 'cpu';
      // 传递模型路径作为环境变量
      const env = { ...globalThis.process.env, 'EMBEDDING_MODEL_PATH': this.modelPath };
      const proc = spawn('python3', [PYTHON_SCRIPT, '--device', device], { env });

      let stdout = '';
      let stderr = '';

      proc.stdout.on('data', (data) => {
        stdout += data.toString();
      });

      proc.stderr.on('data', (data) => {
        stderr += data.toString();
      });

      return new Promise((resolve, reject) => {
        proc.on('close', (code) => {
          if (code !== 0) {
            reject(new Error(`Python script failed: ${stderr}`));
            return;
          }

          try {
            const result = JSON.parse(stdout);
            if (!result.success) {
              reject(new Error(result.error || 'Unknown error'));
              return;
            }

            const embeddings = result.embeddings.map((emb: number[]) => {
              const vec = new Float32Array(emb);
              return this.normalize(vec);
            });

            resolve(embeddings);
          } catch (error) {
            reject(new Error(`Failed to parse Python output: ${error}`));
          }
        });

        // 通过标准输入发送数据
        proc.stdin.write(JSON.stringify({ texts }));
        proc.stdin.end();
      });
    } catch (error) {
      console.error('[GPU Embedding] vectorizeBatch failed:', error);
      throw error;
    }
  }

  /**
   * L2 归一化
   */
  private normalize(vector: Float32Array): Float32Array {
    const norm = Math.sqrt(
      Array.from(vector).reduce((sum, v) => sum + v * v, 0)
    );
    if (norm === 0 || norm === 1) return vector;
    return new Float32Array(Array.from(vector).map(v => v / norm));
  }

  /**
   * 获取 GPU 状态
   */
  async getGpuStatus(): Promise<{ available: boolean; modelDim: number }> {
    return {
      available: this.initialized,
      modelDim: this.modelDim,
    };
  }

  /**
   * 获取模型维度
   */
  getModelDim(): number {
    return this.modelDim;
  }
}
