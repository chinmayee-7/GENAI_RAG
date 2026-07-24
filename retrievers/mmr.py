from langchain_core.documents import Document
from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings

# Define sample documents containing gradient descent information
docs = [
    Document(page_content="Gradient descent is an optimization algorithm used in machine learning."),
    Document(page_content="Gradient descent minimizes the loss function."),
    Document(page_content="Gradient descent is an optimization that minimizes the loss function."),
    Document(page_content="Neural networks use gradient descent for training."),
    Document(page_content="Support Vector Machines are supervised learning algorithms.")
]

# Initialize local HuggingFace Embedding Model
embeddings = HuggingFaceEmbeddings()

# Create Vector Store in memory from documents
vectorstore = Chroma.from_documents(docs, embeddings)

# --- 1. Standard Similarity Search Retriever ---
similarity_retriever = vectorstore.as_retriever(
    search_type="similarity",
    search_kwargs={"k": 3} #keyword arguments
)

query = "What is gradient descent?"

# Execute Similarity Search
similarity_docs = similarity_retriever.invoke(query)

print("--- Similarity Search Results ---")
for doc in similarity_docs:
    print(doc.page_content)

# --- 2. MMR (Maximal Marginal Relevance) Retriever ---
mmr_retriever = vectorstore.as_retriever(
    search_type="mmr",
    search_kwargs={"k": 3}
)

# Execute MMR Search
mmr_docs = mmr_retriever.invoke(query)

print("\n--- MMR Search Results ---")
for doc in mmr_docs:
    print(doc.page_content)