# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Build & Development Commands

```bash
npm install              # Install dependencies
npm run build            # Compile TypeScript to dist/
npm run dev              # Watch mode for development
npm run test             # Run all tests (vitest)
npm run test -- <file>   # Run single test file
npm run lint             # Lint TypeScript files
npm run download-model   # Download BGE embedding model
npm link                 # Link package globally for OpenClaw
```

## Project Overview

OpenClaw email plugin providing IMAP/SMTP email management with RAG (Retrieval-Augmented Generation) knowledge base using FAISS vector search.

### Architecture

```
src/
├── index.ts                 # Plugin entry, registers 9 tools with OpenClaw
├── services/
│   ├── email-service.ts     # IMAP client & SMTP sender (connection pooling)
│   └── relay-service.ts     # Email forwarding rules (design doc only)
├── rag/
│   └── rag-service.ts       # FAISS index management & semantic search
└── embeddings/
    └── gpu-embedding-service.ts  # ONNX Runtime GPU acceleration
```

### Data Flow

1. **Plugin Init** → Creates `servicesMap` (Map<accountId, {email, rag}>)
2. **Email Sync** → IMAP fetch → `RagService.addEmails()` → GPU embedding → FAISS index
3. **Search** → Query → GPU embedding → FAISS search → Return ranked emails
4. **Send Email** → SMTP client (pooled) → Send

### Key Design Decisions

- **Multi-account support**: Uses `Map` to store per-account service instances, avoiding module-level variable leakage
- **GPU Acceleration**: ONNX Runtime with CUDA provider (falls back to CPU)
- **Embedding Model**: BGE-small-zh-v1.5 (512-dim) or fallback to bag-of-words
- **Index Persistence**: FAISS indices saved to `~/.openclaw/plugins/email/faiss-index/`
- **Connection Pooling**: IMAP/SMTP clients reused with auto-reconnect

### Available Tools (registered in index.ts)

| Tool | Description |
|------|-------------|
| `email_search` | Semantic search via FAISS |
| `email_get` | Get full email content by ID |
| `email_get_by_index` | Get email by search result index |
| `email_get_recent` | List recent emails |
| `email_send` | Send email via SMTP |
| `email_sync` | Manual sync (single or all accounts) |
| `email_list_accounts` | List configured accounts |
| `email_rag_stats` | RAG index statistics |
| `email_gpu_status` | Check GPU acceleration status |

### Configuration Schema

OpenClaw stores plugin config at `plugins.entries.email.config`:
- `accounts[]`: Array of email accounts (IMAP/SMTP/auth/rag config)
- `modelPath`: Path to ONNX model directory (default: `~/models/embedding/bge-small-zh-v1.5-onnx/onnx`)
- `syncInterval`: Auto-sync interval (default: 300000ms)

### OpenClaw Integration

**Required files**:
- `openclaw.plugin.json` - Plugin manifest (required for discovery)
- `package.json` with `openclaw.extensions` and `openclaw.plugin` fields

**Plugin loading**: Add plugin path to `plugins.load.paths` in OpenClaw config:
```json
{
  "plugins": {
    "allow": ["email"],
    "load": {
      "paths": ["/path/to/openclaw-plugin-gen"]
    },
    "entries": {
      "email": {
        "enabled": true,
        "config": { ... }
      }
    }
  }
}
```

## Important Notes

- **Model Download**: Run `npm run download-model` or use mirror: `HF_ENDPOINT=https://hf-mirror.com`
- **TypeScript**: Node16 modules, ES2022 target, output to `dist/`
- **Zod Validation**: All tool parameters validated at runtime
- **Error Handling**: User-friendly messages, detailed logs to server
