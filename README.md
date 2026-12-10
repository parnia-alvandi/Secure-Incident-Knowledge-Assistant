# Secure Incident Knowledge Assistant

A local question-answering assistant for computer-security incident documents. You point it at a folder of PDFs, Word files and text files (advisories, NIST guides, incident playbooks), and it answers questions from those documents only, with the source title, page and the passage it relied on. When the documents don't contain the answer, it says so instead of guessing.

This is our project for the APA Center assignment (Bu-Ali Sina University). Everything runs on a normal laptop: an Intel i7-1355U with 16 GB of RAM and no NVIDIA GPU. No document text leaves the machine; the only network connection at run time is to the local Ollama server.

A short Persian summary is at the end of this file.

## What it does

- Reads PDF, DOCX and TXT files, keeps page numbers where they exist, and flags pages that look empty or scanned.
- Splits the text into chunks, embeds them on the CPU and stores them in a local ChromaDB index.
- Retrieves passages with BM25 and vector search together, merges the two lists with Reciprocal Rank Fusion, and re-orders the top candidates with a small cross-encoder.
- Sends the best five passages to a local LLM (qwen2.5:3b-instruct through Ollama), which must cite them as `[1]`, `[2]`, and so on. Answers without a valid citation are not presented as verified.
- Wraps all of this in a small ReAct agent: after a first search, the model decides whether to search again with a better query or to answer.
- Remembers the last three turns of a session, so a follow-up like "Which patch protects against that?" can be resolved. `/reset` clears it.
- Ships with evaluation scripts, a fixed test set, a reproducible demo and 507 pytest tests.

## Why these choices

We had to make everything fit on a CPU-only laptop, so most decisions came down to RAM and latency.

| Part | What we use | Why |
|---|---|---|
| Language | Python 3.11 | The RAG ecosystem (sentence-transformers, ChromaDB, Ollama client) is far more mature than in Go, which mattered for a 7 to 10 day schedule. |
| LLM | qwen2.5:3b-instruct via Ollama | A quantized 3B model runs on this CPU at about 11 tokens/s and fits in memory next to the retrieval models. |
| Embeddings | BAAI/bge-small-en-v1.5 | Small (about 130 MB), fast on CPU and good on English retrieval benchmarks. |
| Vector store | ChromaDB (local, on disk) | No server to run, and it keeps metadata next to each vector. |
| Keyword search | BM25 (our own implementation, `src/sia/retrieval/bm25.py`) | Catches exact terms such as CVE numbers, document IDs and product names that embeddings tend to blur. |
| Fusion | Reciprocal Rank Fusion, k = 60 | Merges the two ranked lists without having to calibrate their scores against each other. |
| Re-ranking | cross-encoder/ms-marco-MiniLM-L-6-v2 | Costs about 0.7 s and 95 MB per question on CPU, which was acceptable for the gain. |

We did not use LangChain or LlamaIndex. The pipeline is short enough that writing it directly kept it easier to test and to explain.

## How a question is answered

```mermaid
flowchart LR
    subgraph Indexing["Indexing (once)"]
        D["data/docs<br/>PDF, DOCX, TXT"] --> I["Text extraction<br/>pypdf, python-docx"]
        I --> C["Chunking<br/>256 tokens, 40 overlap"]
        C --> E["Embeddings<br/>bge-small-en-v1.5"]
        E --> V[("ChromaDB")]
        C --> J[("chunks.jsonl<br/>text + metadata")]
    end
    subgraph Asking["Answering a question"]
        U["scripts/ask.py"] --> M["Session memory<br/>last 3 turns"]
        M --> A["ReAct agent<br/>read-only tools"]
        A --> R["BM25 + vector<br/>+ RRF"]
        R --> X["Cross-encoder<br/>re-ranking"]
        X --> A
        A --> G["qwen2.5:3b-instruct<br/>via Ollama"]
        G --> O["Answer with sources<br/>or 'insufficient evidence'"]
    end
    V --> R
    J --> R
```

Retrieval step by step: vector search and BM25 each return their top 50 chunks, RRF merges them (`score(d) = Σ 1 / (60 + rank(d))`), the cross-encoder re-scores the best 20, and the top 5 go to the model. That is roughly 1,300 tokens of context.

The four retrieval modes can be compared directly: `vector`, `bm25`, `hybrid` and `hybrid_rerank` (the default). Set `retrieval.mode` in `config.yaml` or pass `--mode`.

### The agent

The agent is deliberately small. A free-running loop with a 3B model on this CPU produced too many invalid or repeated steps in our early experiments, so we bounded it tightly.

```mermaid
flowchart TD
    Q["Question"] --> S1["search_documents(question)<br/>run by the code"]
    S1 --> D{"One model decision<br/>JSON, fixed schema"}
    D -- "search_documents(new query)" --> S2["Run the search"]
    S2 --> OB{"New passages?"}
    OB -- "no" --> NP["Stop: no progress"]
    OB -- "yes" --> EV["Merge evidence"]
    D -- "finish" --> EV
    NP --> EV
    EV --> ANS["Answer step<br/>with [n] citations"]
    ANS --> CHK{"Valid citations?"}
    CHK -- "yes" --> OK["ANSWERED<br/>with sources and excerpts"]
    CHK -- "model found nothing" --> IE["INSUFFICIENT EVIDENCE"]
    CHK -- "no valid citation" --> UV["UNVERIFIED"]
```

1. The code runs the first `search_documents` call with the user's question. No LLM is involved yet.
2. The model sees the results and makes one decision, written as JSON that must match a fixed schema: `{"thought": ..., "action": "search_documents", "query": ...}` or `{"thought": ..., "action": "finish"}`. This is the Reason and Act part.
3. If it searched again, the new results are added to the evidence (Observe). If the search brought nothing new, the loop stops with `no_progress`.
4. The answer step writes the final answer from the collected passages.

Limits (in `config.yaml` under `agent`): one model decision per question, 45 seconds for the decision phase, 120 tokens per decision.

The agent has three read-only tools:

| Tool | What it does | Offered to the model by default |
|---|---|---|
| `search_documents(query, k)` | Hybrid search with re-ranking; returns chunk IDs, titles, locations and short snippets | yes |
| `read_chunk(chunk_id)` | Returns the full text of one chunk (capped at 800 characters) | no |
| `get_source_info` | Returns a document's title, file name, pages and chunk count | no |

`read_chunk` and `get_source_info` are implemented and tested, but they are not in the model's menu in the default setup. When we offered them in our experiments, the model used `read_chunk` without improving the evidence, and the larger menu made the 3B model produce fewer valid decisions. We kept the version that measured better.

Memory is a plain list of the last three question/answer pairs, kept in RAM only. Nothing is written to disk. The model uses it to rewrite a follow-up question into a standalone search query.

## Setup

You need Windows 11 (other systems should work but we haven't tested them), Python 3.10 or newer, [Ollama](https://ollama.com), and about 16 GB of RAM.

```powershell
git clone https://github.com/parnia-alvandi/Secure-Incident-Knowledge-Assistant.git

python -m venv venv
.\venv\Scripts\Activate.ps1

pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt

ollama pull qwen2.5:3b-instruct
python scripts/fetch_reranker.py
```

The CPU build of PyTorch is installed first so pip doesn't pull the much larger CUDA build.

### Building the index

Put your documents in `data/docs/` and list them in `data/manifest.yaml`. The first time, the embedding model has to be downloaded, so set `embedding.offline: false` in `config.yaml`, then:

```powershell
python scripts/build_index.py
python scripts/verify_index.py
```

Afterwards set `embedding.offline` back to `true`. From then on everything runs offline.

## Usage

```powershell
python scripts/ask.py --question "Within how long must a Tier 1 supplier notify AIT of an incident?"
python scripts/ask.py                       # interactive session; /reset clears memory, empty line exits
```

Useful options:

| Option | Effect |
|---|---|
| `--trace` | Prints the agent's steps: each tool call, the model's reasoning and what it observed |
| `--no-agent` | Skips the agent decision and answers straight from the first retrieval |
| `--mode vector\|bm25\|hybrid\|hybrid_rerank` | Picks the retrieval mode for this run |
| `--no-llm` | Retrieval only, no answer generation (fast, good for checking what gets retrieved) |
| `--json` | Machine-readable output |

On this laptop a question takes about 50 to 60 seconds with the agent and about 35 seconds without it. Almost all of that is the LLM reading the prompt on the CPU.

Every answer ends in one of these states:

| Status | Meaning |
|---|---|
| ANSWERED | The answer cites at least one retrieved passage correctly. Title, location and excerpt are shown. |
| INSUFFICIENT EVIDENCE | The model found no answer in the passages. The closest passages are still listed so you can check. |
| UNVERIFIED | The model wrote something, but without a valid citation. It is shown with a warning, not as an answer. |
| NO ANSWER | The model produced no usable text. |
| ERROR | Something failed, usually the time budget (`llm.max_total_s`). |

## Testing and evaluation

```powershell
pytest -q        # 507 tests, about 30 seconds
```

### Retrieval

`scripts/eval_retrieval.py --rerank` measures Hit@k and MRR of the retrieval modes on 350 questions. `scripts/compare_retrieval.py` shows the four modes side by side for a few questions (or for your own with `-q`). The measured results and our reading of them are in `docs/retrieval_comparison.md` and `docs/retrieval_cases.md`.

### Agent vs. plain pipeline

Before keeping the agent switched on by default, we compared it against the plain pipeline on the same 80 questions (40 answerable, 40 that the documents cannot answer). We wrote down the pass criteria before running it.

| | Plain pipeline | Agent |
|---|---|---|
| Good answers (answerable questions, correct source cited) | 14 / 40 | 15 / 40 |
| Answers given to unanswerable questions | 0 / 40 | 0 / 40 |
| Answers containing numbers not found in the sources | 4 | 4 |
| Average time per question | 34.3 s | 52.2 s |

The agent passed all four criteria, so it stays on. To be honest about what that means: it was not worse, but it also did not find evidence the plain pipeline had missed. The right passage was in the prompt for 33 of the 40 answerable questions in both cases. Where the agent does help is with follow-up questions, through the query rewriting described above. The real weak point is the answer step: the 3B model sometimes refuses even when the right passage is right there.

Details: `eval/results/e2e_agent_summary.json` and `eval/results/e2e_agent_review.md`.

### Test set for this task

`eval/task4_test_set.json` has 14 ordinary questions spread over 14 different documents, plus 3 questions the documents can't answer. One of those is "What is the capital of Australia?", to check that the model doesn't fall back on general knowledge. We fixed the questions before running anything.

```powershell
python scripts/run_task4_tests.py
```

Results with the agent on (about 70 seconds per question, including starting a fresh process each time):

- 14 answerable questions: 10 ANSWERED, 2 UNVERIFIED, 2 INSUFFICIENT EVIDENCE. The expected document was among the retrieved sources in all 14.
- 3 unanswerable questions: all 3 INSUFFICIENT EVIDENCE.

We then checked every answer by hand (the verdicts are in `eval/results/task4_test_set_agent_review.md`):

- 8 correct.
- 2 partly correct. T4-05 lists three of the four forensic phases. T4-10 gives the right answer but cites a passage that doesn't contain it.
- 2 non-answers (T4-01, T4-11). The model returned only a reference label such as `[Finding 2.H]`; the system marked them UNVERIFIED and did not present them as answers.
- 2 refusals. In T4-02 the supporting passage was in the evidence. In T4-07 the right document was retrieved, but not the right passage.

No wrong answer was presented as verified.

## Demo

`docs/DEMO.md` walks through it. The recorded part runs with:

```powershell
powershell -ExecutionPolicy Bypass -File .\scripts\run_demo.ps1
```

It shows the agent making a tool call and answering with a cited source, and then an unanswerable question being declined. A short interactive part shows the session memory and `/reset`. The transcripts from our run are in `docs/demo/`.

## Security boundaries

- The agent can only call the read-only tools listed above. Its action must match a closed JSON schema, so anything else is rejected.
- It cannot run shell commands or Python code, write files or open network connections. A test checks that the agent modules don't import `os`, `subprocess` or `socket` and don't use `open` or `eval`.
- Network scanning, probing, exploitation and credential testing are outside the scope of this project by design.
- Session memory stays in RAM and is gone after `/reset` or when the program exits.

## Known limitations

- Only English documents and questions have been tested.
- Scanned PDFs without a text layer are not supported; we flag them during ingestion but don't run OCR.
- It is slow on a CPU: about a minute per question with the agent.
- The 3B model sometimes refuses a question it could answer from the retrieved passages. This, not retrieval, is the main thing to improve.
- The citation check confirms that a cited passage exists, not that it actually contains the claim (see T4-10 above).
- A reply that is only a non-numeric label like `[Finding 2.H]` is marked UNVERIFIED, but it doesn't trigger the repair retry that handles replies made of citation markers only.
- The agent makes one decision per question, and `read_chunk` / `get_source_info` are not offered to the model in the default setup.
- We haven't specifically tested prompt-injection attacks hidden in documents, beyond the fixed action schema.

## Project layout

```text
config.yaml          all settings (models, chunking, retrieval, agent limits)
requirements.txt
data/docs/           the document collection
data/manifest.yaml   list of documents and their titles
src/sia/             the application code (ingestion, chunking, embedding, retrieval, agent, answering)
  retrieval/         bm25.py, vector_retriever.py, hybrid.py, reranker.py, factory.py
  embedding/         embedder.py
  agent/             tools, decision step, session memory
scripts/             command-line entry points (ask, build_index, evaluations, demo)
tests/               pytest suite
eval/                questions, test set and evaluation results
docs/                retrieval comparison, demo guide and transcripts
vector_db/           the local index (generated, not in git)
```

---

## خلاصه‌ی فارسی

این پروژه یک دستیار پرسش‌وپاسخ محلی برای اسناد رخدادهای امنیتی است. اسناد PDF، Word و متنی را می‌خواند و فقط بر اساس همان اسناد جواب می‌دهد. هر جواب با عنوان منبع، شماره‌ی صفحه و بخشی از متنی که به آن استناد شده همراه است. اگر جواب در اسناد نباشد، به‌جای حدس‌زدن می‌گوید «شواهد کافی نیست». همه‌چیز روی یک لپ‌تاپ معمولی بدون GPU اجرا می‌شود و هیچ متنی از سیستم خارج نمی‌شود.

**روند کار:** بازیابی با ترکیب BM25 و جستجوی برداری انجام می‌شود. دو فهرست با RRF ادغام می‌شوند و ۲۰ نتیجه‌ی اول با یک cross-encoder دوباره مرتب می‌شوند. پنج بخش برتر به مدل qwen2.5:3b-instruct داده می‌شود که باید با `[n]` به آن‌ها ارجاع دهد.

یک عامل ReAct محدود هم روی این روند قرار دارد. اول کد با خود سؤال جستجو می‌کند. بعد مدل یک تصمیم می‌گیرد: یا با query بهتری دوباره جستجو می‌کند یا پاسخ می‌دهد. سه ابزار read-only وجود دارد، ولی در پیکربندی پیش‌فرض فقط ابزار جستجو در اختیار مدل است. دلیلش در بخش «The agent» آمده است. سه نوبت آخر گفتگو در حافظه می‌ماند تا سؤال‌های پیگیری فهمیده شوند. دستور `/reset` این حافظه را پاک می‌کند.

**نصب و اجرا:** دستورها در بخش «Setup» و «Usage» آمده‌اند. خلاصه‌اش این است:

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
ollama pull qwen2.5:3b-instruct
python scripts/build_index.py
python scripts/ask.py --question "سؤال به انگلیسی" --trace
```

**نتایج اندازه‌گیری‌شده:**
- در مقایسه روی ۸۰ سؤال، عامل از خط لوله‌ی ساده بدتر نبود: ۱۵ در برابر ۱۴ پاسخ خوب. هیچ‌کدام به سؤال‌های بی‌پاسخ جواب ندادند. هزینه‌ی عامل حدود ۱۸ ثانیه‌ی بیشتر برای هر سؤال است.
- در test set این تسک، از ۱۴ سؤال عادی ۸ پاسخ درست، ۲ نیمه‌درست، ۲ بدون پاسخ (UNVERIFIED) و ۲ امتناع بود. هر ۳ سؤال بی‌پاسخ به‌درستی رد شدند. هیچ پاسخ نادرستی به‌عنوان پاسخ تأییدشده نمایش داده نشد.

**محدودیت اصلی:** مدل 3B گاهی با وجود بازیابی بخش درست، از پاسخ امتناع می‌کند. همچنین بررسی ارجاع فقط وجود بخش ارجاع‌شده را تأیید می‌کند، نه اینکه ادعا واقعاً در آن آمده باشد. فهرست کامل محدودیت‌ها در بخش «Known limitations» است.

**مرزهای امنیتی:** عامل فقط ابزارهای read-only دارد. به shell، اجرای کد Python، نوشتن فایل یا شبکه دسترسی ندارد.

**دمو:** راهنما در `docs/DEMO.md` است و خروجی‌های ضبط‌شده در `docs/demo/` قرار دارند.
