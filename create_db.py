import os
import shutil
from dotenv import load_dotenv
from langchain_community.document_loaders import PyMuPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma
from langchain_mistralai import MistralAIEmbeddings

load_dotenv()

db_path = "chroma_main_db"

# Get PDF file path from user
pdf_path = input("Enter PDF file path (e.g., DL.pdf): ").strip()

if not os.path.exists(pdf_path):
    print(f"Error: File '{pdf_path}' not found!")
    exit()

# 1. Clear previous vector store to start fresh with the new book
if os.path.exists(db_path):
    print("Clearing previous vector database...")
    shutil.rmtree(db_path)

# 2. Document Loader
print(f"Loading '{pdf_path}'...")
loader = PyMuPDFLoader(pdf_path)
docs = loader.load()

# Attach filename to metadata for citation formatting
clean_filename = os.path.basename(pdf_path)
for doc in docs:
    doc.metadata["file_name"] = clean_filename

# 3. Text Splitter
print("Splitting text into chunks...")
splitter = RecursiveCharacterTextSplitter(
    chunk_size=1500,
    chunk_overlap=300,
    separators=["\n\n", "\n", ". ", " ", ""]
)
chunks = splitter.split_documents(docs)

# 4. Embeddings & Vector Database Creation (Cloud-Based via Mistral API)
print("Generating Mistral Cloud embeddings and creating fresh ChromaDB...")
embedding_model = MistralAIEmbeddings(
    model="mistral-embed"
)

vector_store = Chroma.from_documents(
    documents=chunks,
    embedding=embedding_model,
    persist_directory=db_path
)

print(f"\nDatabase successfully created at '{db_path}' with {len(chunks)} chunks from '{clean_filename}'!")