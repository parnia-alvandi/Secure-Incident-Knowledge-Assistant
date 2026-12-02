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
- Retrieval evaluation and comparison tools.
- Automated tests using pytest.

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

## 12. Limitations and Notes

- Document processing, embedding generation, retrieval, and LLM inference run locally.
- Initial model downloads require an internet connection.
- English documents and questions are currently supported.
- Scanned PDFs without an extractable text layer are not supported.
- Cross-Encoder re-ranking runs on CPU.
- The system relies on the contents and quality of the indexed documents.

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

## ۱۲. محدودیت‌ها و توضیحات

- پردازش اسناد، تولید Embedding، بازیابی اطلاعات و اجرای مدل زبانی به‌صورت محلی انجام می‌شود.
- دانلود اولیه مدل‌ها به اینترنت نیاز دارد.
- در حال حاضر اسناد و سؤالات انگلیسی پشتیبانی می‌شوند.
- فایل‌های PDF اسکن‌شده که متن قابل استخراج ندارند، پشتیبانی نمی‌شوند.
- Cross-Encoder Re-ranking با استفاده از CPU اجرا می‌شود.
- کیفیت پاسخ‌ها به محتوا و کیفیت اسناد ایندکس‌شده وابسته است.