# CLAUDE.md

This file provides guidance to Claude Code when working with code in this repository.

## Build & Development

```bash
npm install              # Install dependencies
npm run build            # Compile TypeScript to dist/
npm run dev              # Watch mode
npm run download-model   # Download BGE embedding model
```

## Architecture

```
src/
├── index.ts                 # Plugin entry, registers 11 tools
├── services/
│   └── email-service.ts     # IMAP client & SMTP sender
├── rag/
│   └── rag-service.ts       # FAISS index & semantic search
└── embeddings/
    └── gpu-embedding-service.ts  # ONNX Runtime embedding

scripts/
└── embedding-service.py     # Python embedding service
```

## Key Features

- Multi-account email via IMAP/SMTP
- FAISS vector search for semantic email search
- GPU acceleration via ONNX Runtime (configurable)
- Date range query tools

## Configuration

Edit `~/.openclaw/openclaw.json`:
- `useGpu`: boolean (default: false)
- `modelPath`: path to ONNX model
- `accounts[]`: email account configurations