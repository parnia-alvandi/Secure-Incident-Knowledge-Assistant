Secure Incident Knowledge Assistant

A local RAG-based assistant for answering questions about cybersecurity incident documents (PDF, DOCX, TXT).

The system uses local embeddings, ChromaDB, and Ollama to retrieve relevant information and generate answers based on document evidence. Each answer includes its source and relevant excerpt. If sufficient evidence is unavailable, the system reports it instead of guessing.

Requirements
Windows 11
Python 3.10+
Ollama
16 GB RAM recommended
CPU only (no GPU required)
Installation
powershell
git clone <repository-url>
cd <repository-folder>

python -m venv venv
.\venv\Scripts\Activate.ps1

pip install -r requirements.txt

Install CPU-only PyTorch if required:

powershell
pip install torch --index-url https://download.pytorch.org/whl/cpu

Download the local LLM:

powershell
ollama pull qwen2.5:3b-instruct

Download the cross-encoder re-ranker once (needs internet; afterwards everything runs offline):

powershell
python scripts/fetch_reranker.py
Documents and Indexing

Copy the project documents into:

text
data/docs/

Update data/manifest.yaml if necessary.

For the initial embedding model download, set the following option in config.yaml:

yaml
embedding:
  offline: false

Build and verify the index:

powershell
python scripts/build_index.py
python scripts/verify_index.py

After downloading the embedding model, set embedding.offline back to true.

Running

Ask a question:

powershell
python scripts/ask.py --question "Your question here"

Interactive mode:

powershell
python scripts/ask.py

Retrieval only (without Ollama):

powershell
python scripts/ask.py --question "Your question here" --no-llm

JSON output:

powershell
python scripts/ask.py --question "Your question here" --json
Advanced Retrieval (Hybrid Search + Re-ranking)

Four retrieval modes share one interface. Choose one with retrieval.mode in config.yaml (vector, bm25, hybrid, hybrid_rerank) or per run with --mode:

powershell
python scripts/ask.py --mode hybrid_rerank --question "Your question here" --no-llm
python scripts/ask.py --mode vector --question "Your question here" --no-llm
BM25 (src/sia/retrieval/bm25.py): keyword search next to the vector search.
Hybrid (hybrid.py): both top-50 lists fused with Reciprocal Rank Fusion (1 / (60 + rank)).
Cross-encoder re-ranking (reranker.py): the 20 best hybrid results re-scored by cross-encoder/ms-marco-MiniLM-L-6-v2 on CPU (about +0.7 s per question and about +95 MB RAM).

Compare the modes side by side (no LLM, no Ollama needed):

powershell
python scripts/compare_retrieval.py                        # 3 questions chosen by a fixed rule -> docs/retrieval_cases.md
python scripts/compare_retrieval.py -q "your question"     # any question
python scripts/eval_retrieval.py --rerank                  # Hit@k / MRR on 350 questions

What each stage improved, with the measured numbers: docs/retrieval_comparison.md.

Testing
powershell
pytest -q

Evaluation results for five answerable questions and one unanswerable question are stored in docs/demo/.

Response Statuses
ANSWERED: Answer supported by retrieved evidence and valid citations.
INSUFFICIENT EVIDENCE: Available documents do not contain sufficient evidence.
UNVERIFIED: The answer does not contain a valid citation.
Notes
Document processing, embeddings, retrieval, and LLM inference run locally.
Initial model downloads require an internet connection.
English documents and questions are currently supported.
Scanned PDFs without a text layer are not supported.
Retrieval defaults to Hybrid search (BM25 + vector, RRF) with Cross-Encoder re-ranking (retrieval.mode: hybrid_rerank). Set retrieval.mode: vector in config.yaml or pass --mode vector for the plain vector baseline.
دستیار دانش اسناد رخدادهای امنیتی

یک سیستم محلی مبتنی بر معماری RAG برای پاسخ‌گویی به سؤالات مرتبط با اسناد رخدادهای امنیت سایبری (PDF، DOCX و TXT).

این سیستم با استفاده از Embedding محلی، پایگاه داده ChromaDB و مدل زبانی Ollama، اطلاعات مرتبط را بازیابی کرده و بر اساس شواهد موجود در اسناد پاسخ تولید می‌کند. هر پاسخ شامل منبع و بخش مرتبط از متن سند است. در صورت نبود شواهد کافی، سیستم از حدس زدن خودداری می‌کند.

پیش‌نیازها
ویندوز ۱۱
Python نسخه 3.10 یا بالاتر
Ollama
حداقل ۱۶ گیگابایت RAM توصیه می‌شود.
پردازنده CPU (بدون نیاز به GPU)
نصب پروژه
powershell
git clone <repository-url>
cd <repository-folder>

python -m venv venv
.\venv\Scripts\Activate.ps1

pip install -r requirements.txt

در صورت نیاز، نسخه CPU کتابخانه PyTorch را نصب کنید:

powershell
pip install torch --index-url https://download.pytorch.org/whl/cpu

دریافت مدل زبانی:

powershell
ollama pull qwen2.5:3b-instruct

مدل Cross-Encoder را یک‌بار دانلود کنید (نیاز به اینترنت؛ پس از آن همه‌چیز آفلاین کار می‌کند):

powershell
python scripts/fetch_reranker.py
آماده‌سازی اسناد و ساخت ایندکس

اسناد موردنظر را در مسیر زیر قرار دهید:

text
data/docs/

در صورت نیاز، فایل data/manifest.yaml را به‌روزرسانی کنید.

برای دانلود اولیه مدل Embedding، مقدار زیر را در config.yaml تنظیم کنید:

yaml
embedding:
  offline: false

سپس دستورات زیر را اجرا کنید:

powershell
python scripts/build_index.py
python scripts/verify_index.py

پس از دانلود مدل، مقدار embedding.offline را مجدداً روی true قرار دهید.

اجرای پروژه

پرسیدن سؤال:

powershell
python scripts/ask.py --question "سؤال موردنظر"

حالت تعاملی:

powershell
python scripts/ask.py

بازیابی اطلاعات بدون استفاده از Ollama:

powershell
python scripts/ask.py --question "سؤال موردنظر" --no-llm

دریافت خروجی JSON:

powershell
python scripts/ask.py --question "سؤال موردنظر" --json
بازیابی پیشرفته (Hybrid Search و Re-ranking)

چهار حالت بازیابی با یک رابط مشترک وجود دارد. حالت را با retrieval.mode در config.yaml (vector، bm25، hybrid، hybrid_rerank) یا برای هر اجرا با --mode انتخاب کنید:

powershell
python scripts/ask.py --mode hybrid_rerank --question "سؤال موردنظر" --no-llm
python scripts/ask.py --mode vector --question "سؤال موردنظر" --no-llm
BM25 (src/sia/retrieval/bm25.py): جست‌وجوی کلیدواژه‌ای در کنار جست‌وجوی برداری.
Hybrid (hybrid.py): ترکیب دو فهرست ۵۰تایی با Reciprocal Rank Fusion (1 / (60 + rank)).
Cross-Encoder (reranker.py): امتیازدهی دوباره‌ی ۲۰ نتیجه‌ی برتر هیبرید با cross-encoder/ms-marco-MiniLM-L-6-v2 روی CPU (حدود ۰٫۷ ثانیه برای هر سؤال و حدود ۹۵ مگابایت RAM).

مقایسه‌ی حالت‌ها کنار هم (بدون LLM و بدون Ollama):

powershell
python scripts/compare_retrieval.py                        # ۳ سؤال با قاعده‌ی ثابت ← docs/retrieval_cases.md
python scripts/compare_retrieval.py -q "سؤال شما"          # هر سؤال دلخواه
python scripts/eval_retrieval.py --rerank                  # Hit@k و MRR روی ۳۵۰ سؤال

اینکه هر مرحله چه چیزی را بهتر کرد، همراه با اعداد اندازه‌گیری‌شده: docs/retrieval_comparison.md.

اجرای تست‌ها
powershell
pytest -q

نتایج ارزیابی پنج سؤال دارای پاسخ و یک سؤال بدون پاسخ در مسیر docs/demo/ ذخیره می‌شوند.

وضعیت پاسخ‌ها
ANSWERED: پاسخ دارای شواهد بازیابی‌شده و ارجاع معتبر است.
INSUFFICIENT EVIDENCE: اسناد موجود شواهد کافی برای پاسخ‌گویی ندارند.
UNVERIFIED: پاسخ فاقد ارجاع معتبر است.
توضیحات
پردازش اسناد، تولید Embedding، بازیابی اطلاعات و اجرای مدل زبانی به‌صورت محلی انجام می‌شود.
دانلود اولیه مدل‌ها به اینترنت نیاز دارد.
در حال حاضر اسناد و سؤالات انگلیسی پشتیبانی می‌شوند.
فایل‌های PDF اسکن‌شده که متن قابل استخراج ندارند، پشتیبانی نمی‌شوند.
بازیابی به‌صورت پیش‌فرض با Hybrid Search (ترکیب BM25 و بردار با RRF) و Cross-Encoder انجام می‌شود (retrieval.mode: hybrid_rerank). برای بازیابی برداری ساده، مقدار retrieval.mode: vector را در config.yaml بگذارید یا از --mode vector استفاده کنید.