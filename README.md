# 📚 Mistral RAG Document Assistant

A Retrieval-Augmented Generation (RAG) system that lets you chat with your PDF documents. Upload a document, and ask questions — answers are generated strictly from the document's content, with citations to the source file and page number.

Built with **LangChain**, **Mistral AI** (LLM + embeddings), and **ChromaDB**, with both a **Streamlit web app** and a **CLI** interface.

---

## ✨ Features

- 🔍 **Context-grounded answers** — the LLM is instructed to answer only from retrieved document chunks, and explicitly says so when the answer isn't in the document.
- 📄 **Source citations** — every answer cites the source file name and page number (e.g. `[Book: DL.pdf | Page 4]`).
- 💬 **Conversational memory** — follow-up questions and pronouns ("it", "that") are resolved using chat history.
- 🧩 **MMR retrieval** — uses Maximal Marginal Relevance search to reduce redundant chunks and improve context diversity.
- 🖥️ **Two interfaces**:
  - `app.py` — Streamlit web UI with per-user session isolation (each user/session gets its own vector store).
  - `main2.py` — terminal-based chat loop against a persistent shared vector database.
- 🗂️ **Standalone ingestion pipeline** (`createDatabase.py`) to build a reusable ChromaDB from any PDF.

---

## 🏗️ Project Structure

```
GenAI_RAG_Project/
├── app.py                     # Streamlit RAG chat app (per-session vector DB, live PDF upload)
├── main2.py                   # CLI RAG chat app (uses pre-built "chroma_main_db")
├── createDatabase.py          # Script to ingest a PDF and build the persistent ChromaDB
├── requirements.txt           # Python dependencies
├── vectorDatabase/
│   └── DB.py                  # Standalone demo: local HuggingFace embeddings + Chroma similarity search
├── document_loaders/          # Experiments with different LangChain loaders & text splitters
│   ├── pdf.py                 # PyPDFLoader + TokenTextSplitter demo
│   ├── webpage.py             # WebBaseLoader demo (scraping web pages into documents)
│   ├── test.py                # TextLoader + CharacterTextSplitter demo
│   └── notes.txt              # Sample text file used by test.py
├── DL.pdf, ML.pdf, Dot.pdf    # Sample source documents used for testing/ingestion
└── .env                       # API keys (not committed — see Setup below)
```

---

## ⚙️ How It Works

1. **Load** — A PDF is loaded using `PyMuPDFLoader`.
2. **Split** — Text is chunked with `RecursiveCharacterTextSplitter` (chunk size 1500, overlap 300), preserving the source filename and page number in each chunk's metadata.
3. **Embed & Store** — Chunks are embedded using Mistral's `mistral-embed` model and stored in a **ChromaDB** vector store.
4. **Retrieve** — On each query, the retriever fetches the top relevant chunks using **MMR search** (`k=4`, `fetch_k=10`, `lambda_mult=0.5`) to balance relevance and diversity.
5. **Generate** — Retrieved chunks are formatted into a context block (with citations) and passed, along with chat history, to `mistral-large-latest` via a strict system prompt that forbids answering outside the given context.

---

## 🚀 Getting Started

### 1. Clone & install dependencies

```bash
git clone <your-repo-url>
cd GenAI_RAG_Project
python -m venv venv
source venv/bin/activate      # On Windows: venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Set up environment variables

Create a `.env` file in the project root with your API keys:

```env
MISTRAL_API_KEY=your_mistral_api_key
OPENAI_API_KEY=your_openai_api_key
GROQ_API_KEY=your_groq_api_key
HUGGINGFACEHUB_API_TOKEN=your_huggingface_token
GOOGLE_API_KEY=your_google_api_key
OPENROUTER_API_KEY=your_openrouter_api_key
HF_TOKEN=your_huggingface_token
```

> Only `MISTRAL_API_KEY` is required to run `app.py` and `main2.py` — the other keys support optional experiments in `document_loaders/`.

**⚠️ Never commit your `.env` file.** Add it to `.gitignore` before pushing to GitHub.

### 3. Run the Streamlit app (recommended)

```bash
streamlit run app.py
```

Upload a PDF from the sidebar, click **Process Document**, and start asking questions in the chat box. Each browser session gets its own isolated vector store.

### 4. Or run the CLI version

First build a persistent vector database from a PDF:

```bash
python createDatabase.py
# Enter PDF file path when prompted, e.g. DL.pdf
```

Then start the chat loop:

```bash
python main2.py
```

Commands inside the CLI:
- Type a question and press Enter to chat.
- Type `r` to restart the session and reload the database.
- Type `0` to exit.

---

## 🧰 Tech Stack

| Component            | Technology                              |
|-----------------------|------------------------------------------|
| LLM                   | Mistral (`mistral-large-latest`)         |
| Embeddings            | Mistral (`mistral-embed`) / HuggingFace (`all-MiniLM-L6-v2`, local demo) |
| Vector Store          | ChromaDB                                 |
| Orchestration         | LangChain                                |
| PDF Parsing           | PyMuPDF / PyPDF                          |
| Web UI                | Streamlit                                |
| Env Management        | python-dotenv                            |

---

## 📌 Notes

- `vectorDatabase/DB.py` and the `document_loaders/` scripts are standalone learning/experimentation files (loaders, splitters, free local embeddings) and aren't wired into the main app — kept here as reference examples.
- The `retrivers/` folder is currently empty/reserved for future custom retriever implementations.
- Sample PDFs (`DL.pdf`, `ML.pdf`, `Dot.pdf`) are included for quick testing; swap in your own documents as needed.

---

## 📄 License

This project is open source. Add a license of your choice (e.g. MIT) before publishing.
