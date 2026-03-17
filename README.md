![Python](https://img.shields.io/badge/Python-3.11+-blue?logo=python&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-green)
![GitHub release](https://img.shields.io/github/v/release/kogunlowo123/rag-pipeline-hallucination-mitigation)

# 🔍 RAG Pipeline with Hallucination Mitigation

> **Architect:** [Kehinde (Kenny) Samson Ogunlowo](https://github.com/kogunlowo123) | Principal AI Infrastructure & Security Architect
> **Clearance:** Active Secret Clearance | [Citadel Cloud Management](https://citadelcloudmanagement.com)

[![AWS](https://img.shields.io/badge/AWS-232F3E?style=flat-square&logo=amazon-aws&logoColor=FF9900)]()
[![Azure](https://img.shields.io/badge/Azure-0078D4?style=flat-square&logo=microsoft-azure)]()
[![GCP](https://img.shields.io/badge/GCP-4285F4?style=flat-square&logo=google-cloud&logoColor=white)]()
[![LangChain](https://img.shields.io/badge/LangChain-1C3C3C?style=flat-square)]()
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg?style=flat-square)](LICENSE)

Production-grade Retrieval Augmented Generation (RAG) pipeline with comprehensive hallucination detection, mitigation, and monitoring. Drawn from real-world implementations at Cigna (2M+ claims/month AI processing) and Ceretax (500K+ tax transactions), this framework provides enterprise-ready RAG architectures across all three major cloud providers.

---

## Architecture Overview

```
User Query
    │
    ▼
┌─────────────────────────────────────────────────────────────────┐
│                    QUERY PROCESSING LAYER                       │
│   Query classification → Rephrasing → Decomposition            │
│   HyDE (Hypothetical Document Embeddings) → Query expansion    │
├─────────────────────────────────────────────────────────────────┤
│                    RETRIEVAL LAYER                              │
│   Sparse (BM25) + Dense (pgvector/OpenSearch) Hybrid Search    │
│   Reranking (Cross-encoder) → Relevance filtering             │
│   Semantic caching → Retrieved context assembly               │
├─────────────────────────────────────────────────────────────────┤
│                    GENERATION LAYER                             │
│   Context injection → LLM generation (GPT-4/Claude/Gemini)    │
│   Citation grounding → Source attribution                      │
├─────────────────────────────────────────────────────────────────┤
│                    HALLUCINATION MITIGATION                     │
│   Faithfulness scoring → Groundedness check (SelfCheckGPT)    │
│   RAGAS evaluation → Confidence thresholding                   │
│   Human-in-the-loop triggers → Fallback routing               │
├─────────────────────────────────────────────────────────────────┤
│                    OBSERVABILITY LAYER                          │
│   Token economics → Latency tracking → Drift detection        │
│   Prometheus metrics → Grafana dashboards → Alerting          │
└─────────────────────────────────────────────────────────────────┘
```

---

## Hallucination Mitigation Strategies

### Detection Methods
- **Faithfulness Scoring** — RAGAS framework for answer-context alignment
- **SelfCheckGPT** — Consistency sampling across multiple LLM generations  
- **NLI Entailment** — Natural Language Inference to verify claims against retrieved docs
- **Source Attribution** — Every claim linked to a source chunk with confidence score
- **Groundedness API** — Azure AI Content Safety groundedness detection
- **Vertex AI Grounding** — Google Search grounding for factual verification

### Mitigation Strategies
- **Retrieval quality gates** — Minimum similarity threshold before generation
- **Context window management** — Optimal chunk sizes for different LLM context windows
- **Confidence-based routing** — Low-confidence answers trigger human review
- **Multi-source validation** — Cross-referencing claims across multiple retrieved documents
- **Semantic caching** — Reuse validated high-quality answers for similar queries

---

## Cloud Implementations

| Component | AWS | Azure | GCP |
|-----------|-----|-------|-----|
| Vector Store | OpenSearch Serverless | Azure AI Search | Vertex AI Matching Engine |
| Knowledge Base | Bedrock Knowledge Bases | Azure AI Studio | Vertex AI Search |
| LLM | Bedrock (Claude, Titan) | Azure OpenAI (GPT-4) | Vertex AI (Gemini) |
| Embedding | Amazon Titan Embeddings | Azure OpenAI Ada | Vertex AI Text Embeddings |
| Observability | CloudWatch + X-Ray | Azure Monitor + App Insights | Cloud Monitoring + Cloud Trace |

---

## Repository Structure

```
rag-pipeline-hallucination-mitigation/
├── pipeline/
│   ├── ingestion/           # Document chunking, embedding, indexing
│   ├── retrieval/           # Hybrid search, reranking
│   ├── generation/          # Prompt templates, LLM routing
│   └── evaluation/          # RAGAS, faithfulness, groundedness
├── hallucination/
│   ├── detectors/           # SelfCheckGPT, NLI, RAGAS
│   ├── mitigators/          # Routing, fallbacks, human loop
│   └── monitors/            # Drift detection, metric collection
├── terraform/
│   ├── aws/                 # OpenSearch, Bedrock, Lambda
│   ├── azure/               # AI Search, Azure OpenAI, AKS
│   └── gcp/                 # Matching Engine, Vertex AI, GKE
├── examples/
│   ├── healthcare-rag/      # HIPAA-compliant clinical RAG
│   ├── legal-rag/           # Contract analysis RAG
│   └── financial-rag/       # Tax compliance RAG (Ceretax pattern)
└── monitoring/
    ├── dashboards/          # Grafana dashboards
    ├── alerts/              # Alertmanager rules
    └── slos/                # SLO definitions
```

---

## Key Metrics & Performance

From production deployments:
- **40% reduction** in manual review time (Cigna claims processing)
- **99.95%** response groundedness rate post-mitigation
- **Sub-200ms** p95 retrieval latency with semantic caching
- **2M+** claims processed monthly at production scale

---

## Compliance
HIPAA/HITRUST | FedRAMP High | SOC 2 | NIST 800-53 | Zero Trust

---

## Author
**Kehinde (Kenny) Ogunlowo** — [citadelcloudmanagement.com](https://citadelcloudmanagement.com) | kogunlowo@gmail.com | [LinkedIn](https://linkedin.com/in/kehinde-ogunlowo)
