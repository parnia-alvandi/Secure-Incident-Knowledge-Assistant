# Secure Incident Knowledge Assistant

A Local RAG-Based Assistant for Cybersecurity Incident Documents

## 1. Project Overview

Secure Incident Knowledge Assistant is a local Retrieval-Augmented Generation (RAG) system designed to answer questions about cybersecurity incident documents in PDF, DOCX, and TXT formats.

The system processes documents, creates local embeddings, stores document chunks in ChromaDB, and retrieves relevant information to generate evidence-based answers using a local Large Language Model (LLM) through Ollama.

Each answer includes supporting evidence and source references. If the available documents do not contain sufficient information, the system reports insufficient evidence instead of generating an unsupported answer.

The project also implements an Advanced Retrieval pipeline that combines keyword-based and semantic search using BM25, Vector Search, Reciprocal Rank Fusion (RRF), and Cross-Encoder Re-ranking.

## 2. Main Features

- Local document processing for PDF, DOCX, and TXT files.
- Local embedding generation and vector storage using ChromaDB.
- Semantic retrieval using Vector Search.
- Keyword-based retrieval using BM25.
- Hybrid Search combining BM25 and Vector Search.
- Reciprocal Rank Fusion (RRF) for merging retrieval results.
- Cross-Encoder Re-ranking for improving the ordering of retrieved documents.
- Local answer generation using Ollama.
- Source references and supporting excerpts in generated answers.
- Explicit handling of insufficient evidence.
- A bounded ReAct agent (Reason → Act → Observe) with explicitly defined read-only tools.
- Session memory for follow-up questions (`/reset` clears it).
- Retrieval evaluation and comparison tools, and an end-to-end agent evaluation.
- Automated tests using pytest (507 tests).

## 3. Technology Stack

| Component | Technology |
|---|---|
| Programming Language | Python |
| LLM Runtime | Ollama |
| Language Model | qwen2.5:3b-instruct |
| Vector Database | ChromaDB |
| Embeddings | Local Embedding Model |
| Keyword Retrieval | BM25 |
| Hybrid Fusion | Reciprocal Rank Fusion (RRF) |
| Re-ranking | Cross-Encoder |
| Testing | pytest |

## 4. Advanced Retrieval

One of the main objectives of this project is improving retrieval quality beyond basic Vector Search.

Four retrieval modes are implemented through a shared retrieval interface:

- `vector`
- `bm25`
- `hybrid`
- `hybrid_rerank`

The retrieval mode can be configured through `retrieval.mode` in `config.yaml` or selected for an individual execution using the `--mode` argument.

### 4.1 Vector Search

Vector Search retrieves document chunks based on semantic similarity between the user's query and the indexed document embeddings.

This method can retrieve relevant information even when the query does not contain exactly the same keywords as the source document.

### 4.2 BM25

BM25 provides keyword-based retrieval alongside Vector Search.

It is useful when important terms, technical expressions, identifiers, or specific keywords appear in both the query and the source document.

Implementation:

`src/sia/retrieval/bm25.py`

### 4.3 Hybrid Search with Reciprocal Rank Fusion

Hybrid Search combines the ranked results from BM25 and Vector Search.

The two result lists are merged using Reciprocal Rank Fusion (RRF):

`RRF_score(d) = Σ 1 / (k + rank(d))`

The implementation uses `k = 60`.

Both retrieval methods contribute to the final ranking, allowing the system to benefit from semantic similarity and keyword matching.

Implementation:

`src/sia/retrieval/hybrid.py`

### 4.4 Cross-Encoder Re-ranking

After Hybrid Search, the best 20 retrieved candidates are passed to a Cross-Encoder model for re-scoring.

The model evaluates the relationship between the query and each candidate document chunk, producing a more query-specific ranking.

Model:

`cross-encoder/ms-marco-MiniLM-L-6-v2`

The re-ranking process runs locally on CPU.

Measured overhead reported for this configuration:

- Approximately 0.7 seconds per question.
- Approximately 95 MB additional RAM.

Implementation:

`src/sia/retrieval/reranker.py`

### 4.5 Retrieval Pipeline

The complete Advanced Retrieval pipeline is:

1. Receive the user's question.
2. Retrieve relevant chunks using Vector Search.
3. Retrieve relevant chunks using BM25.
4. Merge both ranked lists using RRF.
5. Select the best 20 Hybrid Search candidates.
6. Apply Cross-Encoder Re-ranking.
7. Return the final ranked results to the RAG pipeline.

## 5. Running the Retrieval Modes

Run Hybrid Search with Cross-Encoder Re-ranking:

```powershell
python scripts/ask.py --mode hybrid_rerank --question "Your question here" --no-llm
```

Run Vector Search:

```powershell
python scripts/ask.py --mode vector --question "Your question here" --no-llm
```

Run BM25:

```powershell
python scripts/ask.py --mode bm25 --question "Your question here" --no-llm
```

Run Hybrid Search without re-ranking:

```powershell
python scripts/ask.py --mode hybrid --question "Your question here" --no-llm
```

The `--no-llm` option performs retrieval only, without generating an answer through Ollama.

## 6. Retrieval Comparison and Evaluation

To evaluate the effect of each retrieval stage, the project provides comparison and evaluation scripts.

### 6.1 Side-by-Side Comparison

Compare the four retrieval modes using three questions selected by a fixed rule:

```powershell
python scripts/compare_retrieval.py
```

The generated comparison is saved to:

`docs/retrieval_cases.md`

To compare retrieval results for a custom question:

```powershell
python scripts/compare_retrieval.py -q "Your question here"
```

This comparison makes it possible to inspect how the retrieved documents and their rankings change across the different retrieval methods.

### 6.2 Quantitative Evaluation

Evaluate retrieval performance using Hit@k and Mean Reciprocal Rank (MRR):

```powershell
python scripts/eval_retrieval.py --rerank
```

The evaluation uses a dataset of 350 questions.

### 6.3 Comparison Results

The measured comparison and analysis of the retrieval stages are documented in:

`docs/retrieval_comparison.md`

This document describes what each retrieval stage improves and provides the measured evaluation results.

## 7. Installation

### Requirements

- Windows 11
- Python 3.10 or later
- Ollama
- 16 GB RAM recommended
- CPU-only execution supported

### Create a Virtual Environment

```powershell
git clone <repository-url>
cd <repository-folder>

python -m venv venv
.\venv\Scripts\Activate.ps1

pip install -r requirements.txt
```

If required, install the CPU-only version of PyTorch:

```powershell
pip install torch --index-url https://download.pytorch.org/whl/cpu
```

### Download the Local LLM

```powershell
ollama pull qwen2.5:3b-instruct
```

### Download the Cross-Encoder Model

The Cross-Encoder model needs to be downloaded once. After the required models are available locally, retrieval can run offline.

```powershell
python scripts/fetch_reranker.py
```

## 8. Document Preparation and Indexing

Place the documents in:

`data/docs/`

Update the document manifest if necessary:

`data/manifest.yaml`

For the initial embedding model download, set the following configuration:

```yaml
embedding:
  offline: false
```

Build and verify the index:

```powershell
python scripts/build_index.py
python scripts/verify_index.py
```

After downloading the embedding model, set `embedding.offline` back to `true`.

## 9. Running the Assistant

### Ask a Question

```powershell
python scripts/ask.py --question "Your question here"
```

### Interactive Mode

```powershell
python scripts/ask.py
```

### Retrieval Only

```powershell
python scripts/ask.py --question "Your question here" --no-llm
```

### JSON Output

```powershell
python scripts/ask.py --question "Your question here" --json
```

### Agent Options

The ReAct agent is on by default (`ask.py` → agent → hybrid_rerank retrieval → answer).

```powershell
python scripts/ask.py --question "Your question here" --trace     # show the Reason → Act → Observe cycle
python scripts/ask.py --question "Your question here" --no-agent  # plain pipeline, no agent decision
```

In interactive mode the session keeps the last 3 turns for follow-up questions; type `/reset` to clear the memory.

## 10. Testing

Run the complete test suite:

```powershell
pytest -q
```

The tests cover the project's document processing, retrieval components, evaluation utilities, and other implemented functionality.

## 11. Response Statuses

The assistant uses the following response statuses:

- **ANSWERED:** The answer is supported by retrieved evidence and contains valid citations.
- **INSUFFICIENT EVIDENCE:** The available documents do not contain sufficient evidence to answer the question.
- **UNVERIFIED:** The generated answer does not contain a valid citation.
- **NO ANSWER:** The model produced no usable answer text; nothing is presented as an answer.
- **ERROR:** The run failed, for example because the LLM time budget (`llm.max_total_s`) was exceeded.

## 12. Limitations and Notes

- Document processing, embedding generation, retrieval, and LLM inference run locally.
- Initial model downloads require an internet connection.
- English documents and questions are currently supported.
- Scanned PDFs without an extractable text layer are not supported.
- Cross-Encoder re-ranking runs on CPU.
- The system relies on the contents and quality of the indexed documents.
- The agent is bounded to one model decision per question; `read_chunk` and `get_source_info` are implemented but not offered to the model in the default profile (section 13).
- With a 3B model on CPU, one question takes about 50 s with the agent and about 35 s without it.
- The model sometimes refuses an answerable question even when the right passage was retrieved (answer quality, not retrieval, is the main bottleneck).
- Prompt-injection defenses beyond the closed action schema are not evaluated yet.

## 13. ReAct Agent, Tools and Memory

The assistant runs one integrated flow: **Baseline RAG + Advanced Retrieval + ReAct agent**.

```text
user question ─► session memory (last 3 turns)
              ─► first search_documents call (made by the code with the user's question)
              ─► Reason + Act: ONE model decision, a JSON object constrained by a schema:
                   {"thought": ..., "action": "search_documents", "query": ...}   or   {"thought": ..., "action": "finish"}
              ─► Observe: the tool result is shown to the model / added to the evidence
              ─► answer step (phase-5 RAG prompt, inline [n] citations, citation check)
              ─► answer + sources (title, location, excerpt)
```

**Bounds.** `agent.max_steps: 1` (one model decision per question), `agent.max_total_s: 45`
(wall-clock budget of the decision phase), `agent.decision_tokens: 120`. The loop also stops
when a search brings no new chunks (`no_progress`). The answer call keeps its own budget
(`llm.max_total_s`).

**Tools** (all read-only, defined in `src/sia/agent/`):

| Tool | Purpose | Offered to the model in the default profile |
|---|---|---|
| `search_documents(query, k)` | hybrid search + re-ranking over the indexed chunks; returns ids, titles, locations, snippets | yes |
| `read_chunk(chunk_id)` | document retrieval: the full text of one chunk (capped at `agent.read_chars`) | no (see below) |
| `get_source_info` | source metadata: title, file name, pages, chunk count | no (see below) |

`read_chunk` and `get_source_info` are implemented and covered by tests but are not in the
model's action menu of the default profile S1. In the phase 6 spikes, offering them did not
improve the evidence and a larger menu made the 3B model produce fewer valid decisions on this
CPU, so the measured default keeps the menu at `search_documents` / `finish`.

**Memory.** `SessionMemory` keeps the last `agent.history_turns` (3) question/answer pairs of
the current session in RAM only; nothing is written to disk. It is used by the decision step,
for example to rewrite "Which patch protects systems against that?" into a standalone query.
`/reset` clears it.

**Untrusted content.** Retrieved text is treated as data for the answer, and the agent's action must match a closed JSON schema. A dedicated prompt-injection evaluation is not part of the current results (see limitations).

## 14. Architecture and Workflow Diagrams

### Architecture

```mermaid
flowchart LR
    subgraph Offline["Indexing (offline, once)"]
        D["data/docs<br/>PDF, DOCX, TXT"] --> I["Ingestion<br/>pypdf, python-docx"]
        I --> C["Chunking<br/>256 tokens, 40 overlap"]
        C --> E["Embeddings<br/>bge-small-en-v1.5 (CPU)"]
        E --> V[("ChromaDB<br/>vector index")]
        C --> J[("chunks.jsonl<br/>text + metadata")]
    end
    subgraph Online["Question answering (local)"]
        U["User<br/>scripts/ask.py"] --> M["Session memory<br/>last 3 turns"]
        M --> A["ReAct agent<br/>bounded, read-only tools"]
        A --> R["Hybrid retrieval<br/>BM25 + vector + RRF"]
        R --> X["Cross-encoder re-ranking<br/>ms-marco-MiniLM-L-6-v2"]
        X --> A
        A --> G["Answer step<br/>qwen2.5:3b-instruct via Ollama"]
        G --> O["Answer + sources<br/>title, location, excerpt<br/>or INSUFFICIENT EVIDENCE"]
    end
    V --> R
    J --> R
```

### Workflow of one question

```mermaid
flowchart TD
    Q["Question"] --> S1["search_documents(question)<br/>made by the code"]
    S1 --> D{"Model decision (Reason + Act)<br/>JSON schema, 1 step"}
    D -- "search_documents(new query)" --> S2["Run tool (Act)"]
    S2 --> OB["Observe: new chunks?"]
    OB -- "no new chunks" --> NP["stop: no_progress"]
    OB -- "new chunks" --> EV["merge evidence"]
    D -- "finish" --> EV
    D -- "repeats the question" --> NP
    NP --> EV
    EV --> ANS["Answer step with [n] citations"]
    ANS --> CHK{"Model answer and<br/>citation check"}
    CHK -- "yes" --> OK["ANSWERED + sources and excerpts"]
    CHK -- "model reports missing evidence" --> IE["INSUFFICIENT EVIDENCE"]
    CHK -- "no valid citation" --> UV["UNVERIFIED"]
```

## 15. Evaluation Results (measured)

End-to-end comparison of the plain pipeline and the agent on the same 80 questions
(40 answerable, 40 unanswerable), criteria fixed before the run (phase 6e, `qwen2.5:3b-instruct`,
`hybrid_rerank`, Intel i7-1355U, CPU only):

| Metric | Plain pipeline | Agent (default) |
|---|---|---|
| Good answers (answerable, gold source cited) | 14 / 40 | 15 / 40 |
| False answers to unanswerable questions | 0 / 40 | 0 / 40 |
| Answers with unsupported numbers | 4 | 4 |
| Mean time per question | 34.3 s | 52.2 s |
| Python process RSS | | about 330 MB |

Decision rule result: **KEEP_DEFAULT_ON** (the agent is not worse than the plain pipeline within
the fixed tolerance). Honest reading: the agent did not find evidence that the plain pipeline
missed (the gold passage was in the prompt in 33/40 questions in both arms); its value is the
ReAct cycle and the memory-based rewriting of follow-up questions. The main remaining weakness is
the answer step: the 3B model sometimes refuses although the right passage was retrieved.

Files: `eval/results/e2e_agent_summary.json`, `eval/results/e2e_agent_review.md`.
Retrieval-only results (Hit@k, MRR on 350 questions): `docs/retrieval_comparison.md`.

## 16. Test Set and Demo

**Test set** (`eval/task4_test_set.json`): 14 ordinary questions over 14 documents plus 3
unanswerable questions, fixed before any run. Run it (about 20 minutes on CPU):

```powershell
python scripts/run_task4_tests.py              # agent (default)
python scripts/run_task4_tests.py --no-agent   # plain pipeline, optional comparison
```

The script records status, answer, sources and whether a cited source is the expected document
in `eval/results/task4_test_set_agent_review.md`; the correctness of each answer text is judged
by hand in that file. No score is computed by the script beyond these counts.

Recorded run (agent, default profile; 17 questions, mean 69.6 s per question including the start of a fresh process):

| Group | Result |
|---|---|
| 14 answerable | 10 ANSWERED, 2 UNVERIFIED (answer without a valid citation), 2 INSUFFICIENT EVIDENCE |
| 14 answerable | expected document among the returned sources in 14 of 14 (retrieval check) |
| 3 unanswerable | 3 INSUFFICIENT EVIDENCE, 0 false answers (including "What is the capital of Australia?": general knowledge is not used as evidence) |

The correctness of each answer text is judged by hand in `eval/results/task4_test_set_agent_review.md`.

**Demo** (`docs/DEMO.md`): `powershell -ExecutionPolicy Bypass -File .\scripts\run_demo.ps1` records a ReAct cycle with a tool call and an
evidence-based answer, and an unanswerable question, to `docs/demo/`; a scripted interactive
step shows the session memory and `/reset`.

## 17. Security Boundaries

- The agent can only call the read-only tools listed in section 13; the action is validated
  against a closed JSON schema (unknown actions are rejected).
- No shell, no Python execution, no file writing, no network access by the agent; a test checks
  that the agent modules import none of `os`, `subprocess`, `socket` and use no `open` or `eval`.
- The only network connection at run time is to the local Ollama server (`localhost`).
- Out of scope by design: network scanning, probing, exploitation, credential testing.
- Session memory lives in RAM only and is cleared with `/reset` or when the program exits.


---

# دستیار دانش اسناد رخدادهای امنیتی

یک سیستم محلی مبتنی بر معماری RAG برای پاسخ‌گویی به سؤالات مرتبط با اسناد رخدادهای امنیت سایبری.

## ۱. معرفی پروژه

Secure Incident Knowledge Assistant یک سیستم مبتنی بر معماری Retrieval-Augmented Generation است که با هدف پاسخ‌گویی به سؤالات مرتبط با اسناد رخدادهای امنیت سایبری طراحی شده است.

این سیستم از اسناد PDF، DOCX و TXT پشتیبانی می‌کند. پس از پردازش اسناد، بردارهای معنایی آن‌ها تولید شده و اطلاعات در پایگاه داده ChromaDB ذخیره می‌شوند.

در زمان دریافت سؤال، سیستم اطلاعات مرتبط را بازیابی کرده و با استفاده از مدل زبانی محلی از طریق Ollama، پاسخ مبتنی بر شواهد تولید می‌کند.

هر پاسخ شامل ارجاع به منبع و بخش مرتبط از سند است. در صورت نبود شواهد کافی، سیستم به‌جای حدس زدن، وضعیت نبود شواهد کافی را اعلام می‌کند.

یکی از بخش‌های اصلی پروژه، پیاده‌سازی Advanced Retrieval است که با ترکیب BM25، جست‌وجوی برداری، روش RRF و Cross-Encoder تلاش می‌کند کیفیت بازیابی اطلاعات را بهبود دهد.

## ۲. قابلیت‌های اصلی

- پردازش اسناد PDF، DOCX و TXT
- تولید Embedding به‌صورت محلی
- ذخیره‌سازی بردارها با استفاده از ChromaDB
- جست‌وجوی معنایی با Vector Search
- جست‌وجوی کلیدواژه‌ای با BM25
- ترکیب نتایج با Hybrid Search
- ادغام رتبه‌بندی‌ها با Reciprocal Rank Fusion
- رتبه‌بندی مجدد نتایج با Cross-Encoder
- تولید پاسخ با مدل زبانی محلی Ollama
- ارائه منبع و بخش مرتبط از سند
- جلوگیری از تولید پاسخ بدون شواهد کافی
- ابزارهای مقایسه و ارزیابی کیفیت بازیابی
- تست خودکار با pytest

## ۳. فناوری‌های استفاده‌شده

| بخش | فناوری |
|---|---|
| زبان برنامه‌نویسی | Python |
| اجرای مدل زبانی | Ollama |
| مدل زبانی | qwen2.5:3b-instruct |
| پایگاه داده برداری | ChromaDB |
| تولید Embedding | مدل محلی Embedding |
| بازیابی کلیدواژه‌ای | BM25 |
| ترکیب نتایج | Reciprocal Rank Fusion |
| رتبه‌بندی مجدد | Cross-Encoder |
| تست | pytest |

## ۴. پیاده‌سازی Advanced Retrieval

هدف این بخش، بهبود کیفیت بازیابی اطلاعات نسبت به جست‌وجوی برداری ساده است.

چهار حالت بازیابی از طریق یک رابط مشترک پیاده‌سازی شده‌اند:

- `vector`
- `bm25`
- `hybrid`
- `hybrid_rerank`

حالت بازیابی از طریق مقدار `retrieval.mode` در فایل `config.yaml` یا آرگومان `--mode` قابل انتخاب است.

### ۴.۱. Vector Search

در این روش، قطعات اسناد بر اساس شباهت معنایی میان سؤال کاربر و بردارهای ذخیره‌شده بازیابی می‌شوند.

این روش می‌تواند اطلاعات مرتبط را حتی در شرایطی پیدا کند که کلمات استفاده‌شده در سؤال دقیقاً با متن سند یکسان نباشند.

### ۴.۲. BM25

BM25 یک روش بازیابی مبتنی بر تطبیق کلیدواژه‌ها است که در کنار جست‌وجوی برداری استفاده می‌شود.

این روش برای بازیابی اطلاعاتی که شامل اصطلاحات فنی، شناسه‌ها و کلیدواژه‌های مشخص هستند مفید است.

مسیر پیاده‌سازی:

`src/sia/retrieval/bm25.py`

### ۴.۳. Hybrid Search و روش RRF

در Hybrid Search، نتایج حاصل از BM25 و Vector Search با یکدیگر ترکیب می‌شوند.

برای ادغام رتبه‌بندی دو روش از الگوریتم Reciprocal Rank Fusion استفاده شده است:

`RRF_score(d) = Σ 1 / (k + rank(d))`

مقدار `k = 60` در پیاده‌سازی استفاده شده است.

در این روش، هر دو فهرست نتایج در رتبه‌بندی نهایی نقش دارند و سیستم می‌تواند از مزایای جست‌وجوی معنایی و جست‌وجوی کلیدواژه‌ای به‌صورت هم‌زمان استفاده کند.

مسیر پیاده‌سازی:

`src/sia/retrieval/hybrid.py`

### ۴.۴. Cross-Encoder Re-ranking

پس از اجرای Hybrid Search، تعداد ۲۰ نتیجه برتر برای رتبه‌بندی مجدد به مدل Cross-Encoder ارسال می‌شوند.

این مدل ارتباط میان سؤال و هر قطعه از سند را بررسی کرده و امتیاز جدیدی برای مرتب‌سازی نتایج تولید می‌کند.

مدل مورد استفاده:

`cross-encoder/ms-marco-MiniLM-L-6-v2`

این مرحله به‌صورت محلی و با استفاده از CPU اجرا می‌شود.

هزینه اندازه‌گیری‌شده برای پیکربندی فعلی:

- حدود ۰٫۷ ثانیه زمان اضافه برای هر سؤال
- حدود ۹۵ مگابایت مصرف RAM اضافه

مسیر پیاده‌سازی:

`src/sia/retrieval/reranker.py`

### ۴.۵. جریان کامل بازیابی

فرایند Advanced Retrieval به ترتیب زیر انجام می‌شود:

۱. دریافت سؤال کاربر

۲. بازیابی نتایج مرتبط با Vector Search

۳. بازیابی نتایج مرتبط با BM25

۴. ترکیب دو فهرست نتایج با استفاده از RRF

۵. انتخاب ۲۰ نتیجه برتر Hybrid Search

۶. اجرای Cross-Encoder برای رتبه‌بندی مجدد

۷. ارسال نتایج نهایی به بخش تولید پاسخ RAG

## ۵. اجرای حالت‌های مختلف بازیابی

اجرای Hybrid Search همراه با Cross-Encoder:

```powershell
python scripts/ask.py --mode hybrid_rerank --question "سؤال موردنظر" --no-llm
```

اجرای Vector Search:

```powershell
python scripts/ask.py --mode vector --question "سؤال موردنظر" --no-llm
```

اجرای BM25:

```powershell
python scripts/ask.py --mode bm25 --question "سؤال موردنظر" --no-llm
```

اجرای Hybrid Search بدون Re-ranking:

```powershell
python scripts/ask.py --mode hybrid --question "سؤال موردنظر" --no-llm
```

گزینه `--no-llm` فقط عملیات بازیابی را اجرا می‌کند و برای تولید پاسخ از Ollama استفاده نمی‌کند.

## ۶. مقایسه و ارزیابی بازیابی

برای بررسی تأثیر هر مرحله بر کیفیت بازیابی، دو اسکریپت مقایسه و ارزیابی در پروژه قرار داده شده است.

### ۶.۱. مقایسه روش‌های بازیابی

برای مقایسه چهار روش بازیابی روی سه سؤال که با یک قاعده ثابت انتخاب می‌شوند:

```powershell
python scripts/compare_retrieval.py
```

نتایج در مسیر زیر ذخیره می‌شوند:

`docs/retrieval_cases.md`

برای مقایسه یک سؤال دلخواه:

```powershell
python scripts/compare_retrieval.py -q "سؤال موردنظر"
```

این مقایسه امکان بررسی تغییر نتایج بازیابی و ترتیب رتبه‌بندی اسناد را در روش‌های مختلف فراهم می‌کند.

### ۶.۲. ارزیابی کمی

برای محاسبه معیارهای Hit@k و Mean Reciprocal Rank (MRR):

```powershell
python scripts/eval_retrieval.py --rerank
```

این ارزیابی روی مجموعه‌ای شامل ۳۵۰ سؤال انجام می‌شود.

### ۶.۳. مستندات نتایج مقایسه

تحلیل و نتایج اندازه‌گیری‌شده مربوط به هر مرحله در فایل زیر قرار دارد:

`docs/retrieval_comparison.md`

در این مستند مشخص شده است که هر روش چه بهبودی در بازیابی ایجاد کرده و نتایج ارزیابی چه چیزی را نشان می‌دهند.

## ۷. نصب پروژه

### پیش‌نیازها

- Windows 11
- Python نسخه 3.10 یا بالاتر
- Ollama
- حداقل ۱۶ گیگابایت RAM توصیه می‌شود.
- امکان اجرا با CPU و بدون GPU

### ایجاد محیط مجازی

```powershell
git clone <repository-url>
cd <repository-folder>

python -m venv venv
.\venv\Scripts\Activate.ps1

pip install -r requirements.txt
```

در صورت نیاز، نسخه CPU کتابخانه PyTorch را نصب کنید:

```powershell
pip install torch --index-url https://download.pytorch.org/whl/cpu
```

### دریافت مدل زبانی

```powershell
ollama pull qwen2.5:3b-instruct
```

### دریافت مدل Cross-Encoder

مدل Cross-Encoder باید یک‌بار دانلود شود. پس از دریافت مدل‌های موردنیاز، عملیات بازیابی می‌تواند به‌صورت آفلاین انجام شود.

```powershell
python scripts/fetch_reranker.py
```

## ۸. آماده‌سازی اسناد و ساخت ایندکس

اسناد موردنظر را در مسیر زیر قرار دهید:

`data/docs/`

در صورت نیاز، فایل زیر را به‌روزرسانی کنید:

`data/manifest.yaml`

برای دانلود اولیه مدل Embedding، مقدار زیر را در `config.yaml` تنظیم کنید:

```yaml
embedding:
  offline: false
```

سپس ایندکس را ایجاد و بررسی کنید:

```powershell
python scripts/build_index.py
python scripts/verify_index.py
```

پس از دریافت مدل Embedding، مقدار `embedding.offline` را مجدداً روی `true` قرار دهید.

## ۹. اجرای دستیار

پرسیدن سؤال:

```powershell
python scripts/ask.py --question "سؤال موردنظر"
```

حالت تعاملی:

```powershell
python scripts/ask.py
```

اجرای بازیابی بدون Ollama:

```powershell
python scripts/ask.py --question "سؤال موردنظر" --no-llm
```

دریافت خروجی JSON:

```powershell
python scripts/ask.py --question "سؤال موردنظر" --json
```

عامل ReAct به‌صورت پیش‌فرض فعال است. برای نمایش چرخه از `--trace` و برای اجرای خط لوله‌ی ساده از `--no-agent` استفاده کنید. در حالت تعاملی، دستور `/reset` حافظه‌ی جلسه را پاک می‌کند.

## ۱۰. اجرای تست‌ها

برای اجرای مجموعه تست‌های پروژه:

```powershell
pytest -q
```

تست‌ها بخش‌های مختلف پردازش اسناد، اجزای بازیابی، ابزارهای ارزیابی و سایر قابلیت‌های پیاده‌سازی‌شده را بررسی می‌کنند.

## ۱۱. وضعیت پاسخ‌ها

- **ANSWERED:** پاسخ بر اساس شواهد بازیابی‌شده تولید شده و دارای ارجاع معتبر است.
- **INSUFFICIENT EVIDENCE:** اسناد موجود شواهد کافی برای پاسخ‌گویی ندارند.
- **UNVERIFIED:** پاسخ تولیدشده فاقد ارجاع معتبر است.
- **NO ANSWER:** مدل متن پاسخ قابل استفاده‌ای تولید نکرد.
- **ERROR:** اجرا شکست خورد، مثلاً بودجه‌ی زمانی مدل (`llm.max_total_s`) تمام شد.

## ۱۲. محدودیت‌ها و توضیحات

- پردازش اسناد، تولید Embedding، بازیابی اطلاعات و اجرای مدل زبانی به‌صورت محلی انجام می‌شود.
- دانلود اولیه مدل‌ها به اینترنت نیاز دارد.
- در حال حاضر اسناد و سؤالات انگلیسی پشتیبانی می‌شوند.
- فایل‌های PDF اسکن‌شده که متن قابل استخراج ندارند، پشتیبانی نمی‌شوند.
- Cross-Encoder Re-ranking با استفاده از CPU اجرا می‌شود.
- کیفیت پاسخ‌ها به محتوا و کیفیت اسناد ایندکس‌شده وابسته است.
- عامل در هر سؤال فقط یک تصمیم می‌گیرد و ابزارهای `read_chunk` و `get_source_info` در پروفایل پیش‌فرض در اختیار مدل نیستند.
- مدل 3B گاهی با وجود بازیابی بخش درست، از پاسخ امتناع می‌کند.
- دفاع در برابر prompt injection، فراتر از schema بسته‌ی اکشن‌ها، هنوز ارزیابی نشده است.

## ۱۳. عامل ReAct، ابزارها و حافظه

دستیار یک جریان یکپارچه دارد: **Baseline RAG + Advanced Retrieval + ReAct Agent**. نمودارها و جزئیات کامل در بخش‌های ۱۳ و ۱۴ نسخه انگلیسی آمده است.

- **چرخه:** اول کد با خود سؤال `search_documents` را صدا می‌زند. سپس مدل **یک** تصمیم می‌گیرد (Reason + Act) که یک JSON محدود به schema است: جستجوی تازه با query خودش، یا `finish`. نتیجه‌ی ابزار مشاهده می‌شود (Observe) و پاسخ با ارجاع `[n]` ساخته می‌شود.
- **محدودیت‌ها:** `agent.max_steps: 1`، بودجه‌ی زمانی ۴۵ ثانیه برای فاز تصمیم، و توقف خودکار وقتی جستجو chunk تازه‌ای نیاورد (`no_progress`).
- **ابزارها (همه read-only):** `search_documents` (جستجو)، `read_chunk` (بازیابی متن کامل یک بخش از سند) و `get_source_info` (متادیتای منبع). در پروفایل پیش‌فرض فقط `search_documents` و `finish` در منوی مدل هستند. دو ابزار دیگر پیاده‌سازی و تست شده‌اند، ولی در آزمایش‌های فاز ۶ عرضه‌ی آن‌ها شواهد را بهتر نکرد و منوی بزرگ‌تر تصمیم‌های معتبر مدل 3B را کم کرد.
- **حافظه:** سه نوبت آخر جلسه فقط در RAM نگه داشته می‌شود و برای بازنویسی سؤال‌های پیگیری به کار می‌رود. دستور `/reset` آن را پاک می‌کند.

## ۱۴. نتایج ارزیابی (اندازه‌گیری‌شده)

مقایسه‌ی سرتاسری روی ۸۰ سؤال (۴۰ پاسخ‌دار و ۴۰ بی‌پاسخ)، با معیارهایی که پیش از اجرا ثابت شدند:

| معیار | خط لوله‌ی ساده | عامل (پیش‌فرض) |
|---|---|---|
| پاسخ خوب (سؤال پاسخ‌دار، با ارجاع به منبع درست) | 14 از 40 | 15 از 40 |
| پاسخ نادرست به سؤال بی‌پاسخ | 0 از 40 | 0 از 40 |
| میانگین زمان هر سؤال | 34.3 ثانیه | 52.2 ثانیه |

نتیجه: **KEEP_DEFAULT_ON**. عامل در محدوده‌ی تحمل از پیش تعیین‌شده بدتر از خط لوله‌ی ساده نیست، ولی شاهدی هم پیدا نکرد که خط لوله‌ی ساده از دست داده باشد. ضعف اصلی در مرحله‌ی پاسخ است: مدل 3B گاهی با وجود بازیابی بخش درست، از پاسخ امتناع می‌کند.

## ۱۵. مجموعه‌ی تست و دمو

- **تست:** فایل `eval/task4_test_set.json` شامل ۱۴ سؤال عادی و ۳ سؤال بی‌پاسخ است. اجرا: `python scripts/run_task4_tests.py`. نتیجه در `eval/results/task4_test_set_agent_review.md` ذخیره می‌شود و درستی متن پاسخ‌ها به‌صورت دستی داوری می‌شود. نتیجه‌ی اجرای ثبت‌شده: از ۱۴ سؤال پاسخ‌دار، ۱۰ مورد ANSWERED، ۲ مورد UNVERIFIED و ۲ مورد INSUFFICIENT EVIDENCE بود. سند مورد انتظار در هر ۱۴ مورد میان منابع بازگشتی قرار داشت. هر ۳ سؤال بی‌پاسخ (از جمله «پایتخت استرالیا») به‌درستی INSUFFICIENT EVIDENCE گرفتند. میانگین زمان هر سؤال ۶۹٫۶ ثانیه بود.
- **دمو:** راهنمای کامل در `docs/DEMO.md` است. اجرا: `powershell -ExecutionPolicy Bypass -File .\scripts\run_demo.ps1`. این دمو یک فراخوانی ابزار، یک پاسخ مستند و یک سؤال بی‌پاسخ را ضبط می‌کند. مرحله‌ی تعاملی آن حافظه و `/reset` را نشان می‌دهد.

## ۱۶. مرزهای امنیتی

- عامل فقط ابزارهای read-only بالا را صدا می‌زند و اکشن آن با یک JSON schema بسته اعتبارسنجی می‌شود.
- عامل هیچ دسترسی به shell، اجرای Python، نوشتن فایل یا شبکه ندارد. یک تست بررسی می‌کند که ماژول‌های عامل `os`، `subprocess` و `socket` را import نکنند و از `open` یا `eval` استفاده نکنند.
- تنها اتصال شبکه در زمان اجرا، سرور محلی Ollama است.
- اسکن شبکه، probing، exploitation و تست credential عمداً خارج از دامنه‌ی پروژه هستند.
