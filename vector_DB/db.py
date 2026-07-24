from langchain_community.vectorstores import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from dotenv import load_dotenv
from langchain_core.documents import Document

load_dotenv()

#manually creating docs to do embedding

docs = [
    Document(
        page_content = "Python is widely used in Artificial Intelligence.", 
        metadata = {"source":"AI_book"}
    ),

    Document(
        page_content = "Pandas is used for data analysis in Python.", 
        metadata = {"source":"DataScience_book"}
    ),

    Document(
        page_content = "Neural networks are used in deep learning.", 
        metadata = {"source":"DL_book"}
    )
]

embedding_model = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")

vector_store = Chroma.from_documents(
    documents = docs,
    embedding = embedding_model,
    persist_directory = "chroma_db"
)

result = vector_store.similarity_search(
    "What is used for Data Analysis?",
    k = 2  # it means how much output or embeddings we want to return
)

for r in result:
    print(r.page_content)
    print(r.metadata)

retriever = vector_store.as_retriever()

docs = retriever.invoke("Explain Deep Learning")

for d in docs:
    print(d.page_content)