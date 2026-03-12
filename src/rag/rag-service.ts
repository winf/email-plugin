import type { PluginLogger } from "openclaw/plugin-sdk";
import type { EmailMessage } from "../services/email-service.js";
import { GPUEmbeddingService } from "../embeddings/gpu-embedding-service.js";
import * as fs from "fs";
import * as path from "path";

interface EmailDocument {
  id: string;
  accountId: string;
  embedding: number[];
  metadata: {
    from: string;
    to: string[];
    subject: string;
    date: string;
    text: string;
    html?: string;
    headers?: Record<string, string>;
    messageId?: string;
  };
}

export class RagService {
  private indices: Map<string, { index: any; documents: EmailDocument[] }>;
  private embeddingService: GPUEmbeddingService;
  private logger: PluginLogger;
  private modelInitialized: boolean = false;

  constructor(logger: PluginLogger, useGpu: boolean = false) {
    this.indices = new Map();
    this.embeddingService = new GPUEmbeddingService(useGpu);
    this.logger = logger;
  }

  /**
   * 初始化索引和 GPU 模型
   */
  async initializeIndex(accountId: string, indexPath: string, modelPath?: string): Promise<void> {
    this.logger.info(`[RAG] Initializing index for ${accountId}`);

    // 设置模型路径供 embedding service 使用
    if (modelPath) {
      this.embeddingService.modelPath = modelPath;
    }

    // 初始化 GPU 嵌入模型（仅一次）
    if (!this.modelInitialized) {
      try {
        const modelDir = modelPath || `${process.env.HOME}/models/embedding/bge-small-zh`;
        await this.embeddingService.initialize(modelDir, 'bge-small-zh-v1.5');
        this.modelInitialized = true;
        this.logger.info('[RAG] GPU embedding model initialized');
      } catch (error) {
        this.logger.error(`[RAG] Failed to initialize GPU model: ${error}`);
        throw error;
      }
    }

    const faiss = await import("faiss-node");
    const IndexFlatL2 = faiss.default.IndexFlatL2;
    const indexDir = indexPath.replace("~", process.env.HOME || "");
    const indexFile = `${indexDir}/${accountId}.faiss`;
    const documentsFile = `${indexDir}/${accountId}.documents.json`;

    let index: any;
    let documents: EmailDocument[] = [];

    try {
      const fs = await import("fs");
      const path = await import("path");

      if (fs.existsSync(indexFile) && fs.existsSync(documentsFile)) {
        // 加载现有索引
        const indexBuffer = fs.readFileSync(indexFile);
        index = IndexFlatL2.fromBuffer(indexBuffer);
        documents = JSON.parse(fs.readFileSync(documentsFile, "utf-8"));
        this.logger.info(`[RAG] Loaded ${documents.length} documents`);
      } else {
        // 创建新索引
        const modelDim = this.embeddingService.getModelDim();
        index = new IndexFlatL2(modelDim);
        fs.mkdirSync(path.dirname(indexFile), { recursive: true });
        documents = [];
        this.logger.info('[RAG] Created new empty index');
      }
    } catch (error) {
      this.logger.error(`[RAG] Failed to load index: ${error}`);
      const faiss = await import("faiss-node");
      const IndexFlatL2 = faiss.default.IndexFlatL2;
      const modelDim = this.embeddingService.getModelDim();
      index = new IndexFlatL2(modelDim);
      documents = [];
    }

    this.indices.set(accountId, { index, documents });
  }

  /**
   * 批量添加邮件到索引（GPU 加速，每 10 封向量化一次）
   */
  async addEmails(accountId: string, emails: EmailMessage[]): Promise<void> {
    const indexData = this.indices.get(accountId);
    if (!indexData) {
      this.logger.warn(`[RAG] Index not initialized for ${accountId}`);
      return;
    }

    const { index, documents } = indexData;
    const indexDir = path.join(process.env.HOME || "", ".openclaw", "plugins", "email", "faiss-index");

    // 确保目录存在
    fs.mkdirSync(indexDir, { recursive: true });

    // 过滤新邮件
    const newEmails = emails.filter(e => !documents.some(d => d.id === e.id));
    if (newEmails.length === 0) {
      this.logger.debug(`[RAG] No new emails for ${accountId}`);
      return;
    }

    this.logger.info(`[RAG] Processing ${newEmails.length} new emails`);

    // 准备文本：发件人 + 标题 + 正文（与 Python 脚本一致）
    const texts = newEmails.map(e => `From: ${e.from}\nSubject: ${e.subject}\n\n${e.text}`);

    // GPU 批量生成嵌入（每 10 封）
    let embeddings: Float32Array[];
    try {
      embeddings = await this.embeddingService.vectorizeBatch(texts);
      this.logger.info(`[RAG] GPU embedded ${embeddings.length} emails`);
    } catch (error) {
      this.logger.error(`[RAG] Failed to generate embeddings: ${error}`);
      return;
    }

    // 逐封添加到索引并保存（每封都持久化）
    for (let i = 0; i < newEmails.length; i++) {
      const email = newEmails[i];
      const embedding = embeddings[i];

      // FAISS 需要数组形式
      index.add(Array.from(embedding));

      const doc: EmailDocument = {
        id: email.id,
        accountId,
        embedding: Array.from(embedding),
        metadata: {
          from: email.from,
          to: email.to,
          subject: email.subject,
          date: email.date.toISOString(),
          text: email.text,
          html: email.html,
          headers: email.headers,
          messageId: email.messageId,
        },
      };
      documents.push(doc);

      // 保存完整邮件到单独文件（每封都保存）
      const emailFile = path.join(indexDir, `${accountId}-${email.id}.json`);
      try {
        fs.writeFileSync(emailFile, JSON.stringify({
          id: email.id,
          accountId: email.accountId,
          messageId: email.messageId,
          from: email.from,
          to: email.to,
          subject: email.subject,
          date: email.date.toISOString(),
          text: email.text,
          html: email.html,
          headers: email.headers,
        }, null, 2), 'utf-8');
        this.logger.info(`[RAG] Saved #${email.id}: ${email.subject.substring(0, 40) || '(no subject)'}`);
      } catch (error) {
        this.logger.warn(`[RAG] Failed to save email ${email.id}: ${error}`);
      }

      // 每封邮件后都保存索引和文档列表
      await this.saveIndexLocked(accountId, indexDir, index, documents);
    }

    this.logger.info(`[RAG] Added and saved ${newEmails.length} emails for ${accountId}`);
  }

  /**
   * 保存索引（需要持有锁）
   */
  private async saveIndexLocked(accountId: string, indexDir: string, index: any, documents: EmailDocument[]): Promise<void> {
    try {
      const faiss = await import("faiss-node");
      const indexFile = path.join(indexDir, `${accountId}.faiss`);
      const documentsFile = path.join(indexDir, `${accountId}.documents.json`);

      // 保存 FAISS 索引
      const indexBuffer = index.toBuffer();
      fs.writeFileSync(indexFile, indexBuffer);

      // 保存文档列表（不包含 embedding 以减小文件大小）
      const documentsWithoutEmbedding = documents.map(d => ({
        id: d.id,
        accountId: d.accountId,
        metadata: d.metadata,
      }));
      fs.writeFileSync(documentsFile, JSON.stringify(documentsWithoutEmbedding, null, 2), 'utf-8');

      this.logger.debug(`[RAG] Saved index and ${documents.length} documents for ${accountId}`);
    } catch (error) {
      this.logger.error(`[RAG] Failed to save index: ${error}`);
    }
  }

  /**
   * 语义搜索（GPU 加速查询，返回完整邮件内容）
   * 如果查询包含"周报"，返回所有周报邮件；否则返回语义相似的邮件
   */
  async search(accountId: string, query: string, limit: number = 5): Promise<any[]> {
    const indexData = this.indices.get(accountId);
    if (!indexData) {
      throw new Error(`Index not found for ${accountId}`);
    }

    const { index, documents } = indexData;
    if (documents.length === 0) {
      this.logger.warn(`[RAG] No documents in index for ${accountId}`);
      return [];
    }

    this.logger.info(`[RAG] Searching for "${query}" in ${documents.length} documents...`);

    // 检查是否搜索周报
    const isWeeklyReportQuery = query.includes('周报');
    this.logger.info(`[RAG] isWeeklyReportQuery: ${isWeeklyReportQuery}`);

    if (isWeeklyReportQuery) {
      // 周报查询：返回所有周报邮件，按语义相似度排序
      const weeklyReports = documents
        .map((doc, idx) => ({ doc, idx }))
        .filter(({ doc }) => doc.metadata.subject.includes('周报'));

      this.logger.info(`[RAG] Found ${weeklyReports.length} weekly reports in documents`);

      if (weeklyReports.length === 0) {
        this.logger.info(`[RAG] No weekly reports found`);
        return [];
      }

      // 用语义搜索对周报排序
      const queryVector = await this.embeddingService.vectorize(query);
      const k = documents.length;
      const { distances, labels } = index.search(Array.from(queryVector), k);

      const indexDir = path.join(process.env.HOME || "", ".openclaw", "plugins", "email", "faiss-index");
      const results = [];

      // 按语义相似度返回周报
      for (let i = 0; i < k; i++) {
        const label = labels[i];
        if (label >= 0 && label < documents.length) {
          const doc = documents[label];
          if (doc.metadata.subject.includes('周报')) {
            const emailFile = path.join(indexDir, `${accountId}-${doc.id}.json`);
            try {
              if (fs.existsSync(emailFile)) {
                const fullEmail = JSON.parse(fs.readFileSync(emailFile, "utf-8"));
                results.push({
                  email: fullEmail,
                  score: distances[i],
                });
              } else {
                results.push({
                  email: {
                    id: doc.id,
                    accountId: doc.accountId,
                    subject: doc.metadata.subject,
                    from: doc.metadata.from,
                    to: doc.metadata.to,
                    date: doc.metadata.date,
                    text: doc.metadata.text,
                  },
                  score: distances[i],
                });
              }
            } catch (error) {
              this.logger.warn(`[RAG] Failed to load email ${doc.id}: ${error}`);
            }
          }
        }
      }

      this.logger.info(`[RAG] Found ${results.length} weekly reports`);
      return results;
    } else {
      // 普通查询：返回语义相似的邮件
      const queryVector = await this.embeddingService.vectorize(query);
      const k = Math.min(limit, documents.length);
      const { distances, labels } = index.search(Array.from(queryVector), k);

      this.logger.info(`[RAG] Search results: labels=[${labels.join(',')}] distances=[${distances.map((d: number) => d.toFixed(4)).join(',')}]`);

      const indexDir = path.join(process.env.HOME || "", ".openclaw", "plugins", "email", "faiss-index");
      const results = [];

      for (let i = 0; i < labels.length; i++) {
        const label = labels[i];
        if (label >= 0 && label < documents.length) {
          const doc = documents[label];
          const emailFile = path.join(indexDir, `${accountId}-${doc.id}.json`);
          try {
            if (fs.existsSync(emailFile)) {
              const fullEmail = JSON.parse(fs.readFileSync(emailFile, "utf-8"));
              this.logger.debug(`[RAG] Loaded email from file: ${doc.id}`);
              results.push({
                email: fullEmail,
                score: distances[i],
              });
            } else {
              results.push({
                email: {
                  id: doc.id,
                  accountId: doc.accountId,
                  subject: doc.metadata.subject,
                  from: doc.metadata.from,
                  to: doc.metadata.to,
                  date: doc.metadata.date,
                  text: doc.metadata.text,
                },
                score: distances[i],
              });
            }
          } catch (error) {
            this.logger.warn(`[RAG] Failed to load email ${doc.id}: ${error}`);
          }
        }
      }

      return results;
    }
  }

  /**
   * 在指定文档集合中进行语义搜索
   */
  async searchInDocuments(documents: EmailDocument[], query: string, limit: number = 5): Promise<any[]> {
    if (documents.length === 0) {
      return [];
    }

    this.logger.info(`[RAG] Searching for "${query}" in ${documents.length} filtered documents...`);

    try {
      // 创建临时 FAISS 索引进行搜索
      const { IndexFlatIP } = await import("faiss-node");
      const tempIndex = new IndexFlatIP(512); // BGE-small-zh-v1.5 是 512 维

      // 添加文档向量 - 一次添加一个
      for (const doc of documents) {
        tempIndex.add(Array.from(doc.embedding));
      }

      // 执行搜索
      const queryVector = await this.embeddingService.vectorize(query);
      const k = Math.min(limit, documents.length);
      const { distances, labels } = tempIndex.search(Array.from(queryVector), k);

      this.logger.info(`[RAG] Date-range search results: labels=[${labels.join(',')}] distances=[${distances.map((d: number) => d.toFixed(4)).join(',')}]`);

      const indexDir = path.join(process.env.HOME || "", ".openclaw", "plugins", "email", "faiss-index");
      const results = [];

      for (let i = 0; i < labels.length; i++) {
        const label = labels[i];
        if (label >= 0 && label < documents.length) {
          const doc = documents[label];
          const emailFile = path.join(indexDir, `${doc.accountId}-${doc.id}.json`);
          try {
            if (fs.existsSync(emailFile)) {
              const fullEmail = JSON.parse(fs.readFileSync(emailFile, "utf-8"));
              results.push({
                email: fullEmail,
                score: distances[i],
              });
            } else {
              results.push({
                email: {
                  id: doc.id,
                  accountId: doc.accountId,
                  subject: doc.metadata.subject,
                  from: doc.metadata.from,
                  to: doc.metadata.to,
                  date: doc.metadata.date,
                  text: doc.metadata.text,
                },
                score: distances[i],
              });
            }
          } catch (error) {
            this.logger.warn(`[RAG] Failed to load email ${doc.id}: ${error}`);
          }
        }
      }

      return results;
    } catch (error) {
      this.logger.error(`[RAG] searchInDocuments failed: ${error}`);
      return [];
    }
  }

  /**
   * 获取完整邮件内容（从本地 JSON 文件读取）
   */
  async getFullEmailContent(accountId: string, emailId: string): Promise<any | null> {
    const indexDir = path.join(process.env.HOME || "", ".openclaw", "plugins", "email", "faiss-index");
    const emailFile = path.join(indexDir, `${accountId}-${emailId}.json`);

    try {
      if (!fs.existsSync(emailFile)) {
        this.logger.warn(`[RAG] Email file not found: ${emailFile}`);
        return null;
      }

      const content = fs.readFileSync(emailFile, "utf-8");
      const email = JSON.parse(content);
      this.logger.debug(`[RAG] Loaded email from file: ${emailId}`);
      return email;
    } catch (error) {
      this.logger.error(`[RAG] Failed to load email file ${emailFile}: ${error}`);
      return null;
    }
  }

  /**
   * 保存索引到磁盘（公开方法，由 close() 调用）
   */
  async saveIndex(accountId: string): Promise<void> {
    const indexData = this.indices.get(accountId);
    if (!indexData) return;

    const indexDir = path.join(process.env.HOME || "", ".openclaw", "plugins", "email", "faiss-index");
    await this.saveIndexLocked(accountId, indexDir, indexData.index, indexData.documents);
    this.logger.info(`[RAG] Saved index for ${accountId}`);
  }

  /**
   * 关闭服务（保存所有索引）
   */
  async close(): Promise<void> {
    const savePromises = [];
    for (const accountId of this.indices.keys()) {
      savePromises.push(this.saveIndex(accountId));
    }
    await Promise.all(savePromises);
    this.logger.info('[RAG] Service closed');
  }

  /**
   * 获取统计信息（从文件系统读取）
   */
  getStats(accountId: string): { totalDocuments: number; indexSize: number; modelDim: number; emailFiles: number } | null {
    const indexDir = path.join(process.env.HOME || "", ".openclaw", "plugins", "email", "faiss-index");

    // 尝试从内存获取
    const indexData = this.indices.get(accountId);
    const modelDim = this.embeddingService.getModelDim();

    // 统计 JSON 文件数量
    let emailFiles = 0;
    try {
      if (fs.existsSync(indexDir)) {
        const files = fs.readdirSync(indexDir);
        emailFiles = files.filter(f => f.startsWith(`${accountId}-`) && f.endsWith('.json') && !f.includes('documents')).length;
      }
    } catch (error) {
      this.logger.warn(`[RAG] Failed to count email files: ${error}`);
    }

    return {
      totalDocuments: indexData?.documents.length || emailFiles,
      indexSize: (indexData?.documents.length || emailFiles) * modelDim * 4,
      modelDim,
      emailFiles,
    };
  }

  /**
   * 获取 GPU 状态
   */
  async getGpuStatus(): Promise<{ available: boolean; modelDim: number }> {
    return await this.embeddingService.getGpuStatus();
  }

  /**
   * 获取索引数据（供外部调用）
   */
  getIndexData(): { index: any; documents: EmailDocument[] } | null {
    // 返回第一个账户的索引数据（简化处理）
    const firstAccountId = this.indices.keys().next().value;
    if (!firstAccountId) return null;
    return this.indices.get(firstAccountId) || null;
  }
}
