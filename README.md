# rag-evaluation-framework
A collection of Ragas-based evaluation scripts for Retrieval-Augmented Generation (RAG).

# RAG-Eval Ops: Automated Evaluation Framework for LLM Chatbots

An automated, metrics-driven evaluation pipeline designed to quantify the performance, accuracy, and safety of Retrieval-Augmented Generation (RAG) systems. Built on top of the Ragas framework, this repository provides data scientists and LLM engineers with production-grade insights into retrieval quality and generation fidelity.

## 🌟 Key Features

*   **Synthesized Evaluation Dataset Generation:** Automatically converts source documents into robust QA evaluation pairs.
*   **End-to-End Pipeline Metrics:** Evaluates both the retrieval mechanism and the LLM generation layer independently.
*   **Interactive HTML Reports:** Merges, aggregates, and visualizes evaluation runs into clean, shareable dashboards.
*   **Environment Isolated Configuration:** Fully containerized dependency management via clean requirements tracking.

---

## 📐 Architecture & Workflow

1. **Ingestion & Generation (`generate_eval_dataset.py`)**: Consumes raw domain knowledge bases to synthesize ground-truth question-context-answer triplets.
2. **Execution (`commerce_pipeline.py`)**: Runs the production RAG pipeline against the dataset to gather generated answers and retrieved contexts.
3. **Evaluation Engine (`run_ragas.py` & `evaluate_qa.py`)**: Evaluates the system using advanced LLM-assisted metrics.
4. **Reporting (`generate_html.py` & `merge_results.py`)**: Consolidates raw execution statistics into stakeholder-ready visual reports.

---

## 📊 Evaluation Metrics Evaluated

The framework evaluates system performance across the four critical pillars of RAG engineering:

| Component | Metric | What it Measures |
| :--- | :--- | :--- |
| **Generation Layer** | **Faithfulness** | Factual consistency of the generated answer against the retrieved context (Hallucination detection). |
| **Generation Layer** | **Answer Relevance** | How directly the generated response addresses the user's initial query. |
| **Retrieval Layer** | **Context Precision** | Whether the ground-truth information is prioritized high up in the retrieved context chunk list. |
| **Retrieval Layer** | **Context Recall** | Whether the retrieval system successfully fetched all necessary information required to answer the query. |

---

## 🛠️ Quick Start & Setup

### 1. Prerequisites
Ensure you have Python 3.9+ installed. Clone this repository and configure your environment variables:

```bash
git clone [https://github.com/vishnu9315/rag-evaluation-framework.git](https://github.com/vishnu9315/rag-evaluation-framework.git)
cd rag-evaluation-framework
cp .env.example .env
