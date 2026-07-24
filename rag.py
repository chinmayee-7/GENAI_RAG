import sys
import os
from dotenv import load_dotenv
from langchain_mistralai import ChatMistralAI, MistralAIEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.chat_history import InMemoryChatMessageHistory

load_dotenv()

# -----------------------------
# 1. Embedding Model & LLM Initialization
# -----------------------------
embedding_model = MistralAIEmbeddings(model="mistral-embed")
mistral_model = ChatMistralAI(model="mistral-large-latest")

# -----------------------------
# 2. Memory Setup
# -----------------------------
chat_history = InMemoryChatMessageHistory()

# -----------------------------
# 3. Prompt Template
# -----------------------------
prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            """
You are a helpful and precise AI assistant.

### Core Instructions:
1. **Fact Retrieval:** Answer the user's question using ONLY the facts provided in the "Context" section below. Do not use outside knowledge or assume details not present in the context.
2. **Citations:** Always cite the source book name and page number(s) provided in the context header (e.g., "[Book: DL.pdf | Page 4]") when mentioning facts.
3. **Conversation History:** Use the previous conversation history solely to understand follow-up questions, resolve references (e.g., "it", "they", "that"), and maintain continuity.
4. **Fallback:** If the answer cannot be found in or directly inferred from the provided context, reply exactly with:
   "I cannot find the answer to that in the provided documents."
5. **Formatting:** Keep your answers clear, accurate, and concise.
"""
        ),
        MessagesPlaceholder(variable_name="chat_history"),
        (
            "human",
            """
Context:
{context}

Question:
{question}
"""
        )
    ]
)

print("\n--------------------------------------------------")
print("RAG System initialized with Mistral Cloud Embeddings.")
print("Commands: Type '0' to exit | Type 'r' to restart session with updated book.")
print("--------------------------------------------------\n")

# Connect to ChromaDB at startup
vectorstore = Chroma(
    persist_directory="chroma_main_db",
    embedding_function=embedding_model
)
retriever = vectorstore.as_retriever(
    search_type="mmr",
    search_kwargs={"k": 4, "fetch_k": 10, "lambda_mult": 0.5}
)

# -----------------------------
# 4. Application Loop
# -----------------------------
while True:
    query = input("\nYou : ").strip()

    if query == "0":
        break

    # Restart feature: re-runs this script from scratch
    if query.lower() == "r":
        print("\nRestarting system and reloading ChromaDB...")
        os.execv(sys.executable, [sys.executable] + sys.argv)

    if not query:
        continue

    # Retrieve relevant document chunks
    docs = retriever.invoke(query)

    # Format context and attach Book Name + Page Number
    formatted_context_chunks = []
    for doc in docs:
        file_name = doc.metadata.get("file_name", "Document")
        page_num = doc.metadata.get("page", 0) + 1  # 0-indexed to 1-indexed
        chunk_text = f"[Book: {file_name} | Page: {page_num}]\n{doc.page_content}"
        formatted_context_chunks.append(chunk_text)

    context = "\n\n---\n\n".join(formatted_context_chunks)

    # Build prompt payload
    final_prompt = prompt.invoke(
        {
            "context": context,
            "question": query,
            "chat_history": chat_history.messages
        }
    )

    # Query the LLM
    response = mistral_model.invoke(final_prompt)

    # Update conversation history
    chat_history.add_user_message(query)
    chat_history.add_ai_message(response.content)

    # Display output
    print(f"\nAI: {response.content}")