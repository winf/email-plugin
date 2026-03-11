declare module 'onnxruntime-node' {
  export namespace ort {
    export class Tensor {
      constructor(type: string, data: ArrayBufferView | bigint[], dims: number[]);
      type: string;
      data: ArrayBufferView | bigint[];
      dims: number[];
    }

    export interface InferenceSessionOptions {
      executionProviders?: Array<string | { name: string; [key: string]: any }>;
      graphOptimizationLevel?: 'all' | 'basic' | 'extended';
      intraOpNumThreads?: number;
      interOpNumThreads?: number;
    }

    export interface InferenceSession {
      run(feeds: Record<string, Tensor>): Promise<Record<string, Tensor>>;
      nodeNames?: string[];
    }

    export interface InferenceSessionStatic {
      create(modelPath: string, options?: InferenceSessionOptions): Promise<InferenceSession>;
    }

    export const InferenceSession: InferenceSessionStatic;
  }
}
