import streamlit as st
import os
import tempfile
from dotenv import load_dotenv

from langchain_mistralai import ChatMistralAI, MistralAIEmbeddings
from langchain_community.document_loaders import PyMuPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.chat_history import InMemoryChatMessageHistory

# Load environment variables (.env file locally, Streamlit Secrets in Cloud)
load_dotenv()

# --- Page Config ---
st.set_page_config(page_title="Mistral RAG Assistant", page_icon="📚", layout="wide")
st.title("📚 Mistral RAG Document Assistant")

# --- Initialize Session State ---
if "messages" not in st.session_state:
    st.session_state.messages = []
if "chat_history" not in st.session_state:
    st.session_state.chat_history = InMemoryChatMessageHistory()
if "vectorstore" not in st.session_state:
    st.session_state.vectorstore = None

# --- Cache Shared Models ---
@st.cache_resource
def load_models():
    embedding_model = MistralAIEmbeddings(model="mistral-embed")
    llm = ChatMistralAI(model="mistral-large-latest")
    return embedding_model, llm

embedding_model, mistral_model = load_models()

# --- Sidebar: Document Upload & Management ---
with st.sidebar:
    st.header("⚙️ Document Management")
    uploaded_file = st.file_uploader("Upload a PDF book/document", type=["pdf"])
    
    if st.button("Process Document", type="primary") and uploaded_file:
        with st.spinner("Processing document... This may take a minute."):
            # 1. Save uploaded file temporarily
            with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp_file:
                tmp_file.write(uploaded_file.getvalue())
                tmp_path = tmp_file.name
            
            # 2. Load & Attach Metadata
            loader = PyMuPDFLoader(tmp_path)
            docs = loader.load()
            clean_filename = uploaded_file.name
            for doc in docs:
                doc.metadata["file_name"] = clean_filename
                
            # 3. Split Text into Chunks
            splitter = RecursiveCharacterTextSplitter(
                chunk_size=1500,
                chunk_overlap=300,
                separators=["\n\n", "\n", ". ", " ", ""]
            )
            chunks = splitter.split_documents(docs)
            
            # 4. Store IN-MEMORY in smaller batches to avoid HTTP/API payload limit errors
            batch_size = 50
            vectorstore = Chroma(embedding_function=embedding_model)

            for i in range(0, len(chunks), batch_size):
                batch = chunks[i : i + batch_size]
                vectorstore.add_documents(documents=batch)

            st.session_state.vectorstore = vectorstore
            
            # Clean up temporary local file
            os.remove(tmp_path)
            
            # Reset chat history for new document
            st.session_state.messages = []
            st.session_state.chat_history.clear()
            st.success(f"Successfully processed **{clean_filename}** ({len(chunks)} chunks)!")

    st.divider()
    if st.button("Clear Chat History"):
        st.session_state.messages = []
        st.session_state.chat_history.clear()
        st.rerun()

# --- Prompt Template ---
prompt_template = ChatPromptTemplate.from_messages(
    [
        ("system", """You are a helpful and precise AI assistant.
        
### Core Instructions:
1. **Fact Retrieval:** Answer the user's question using ONLY the facts provided in the "Context" section below. Do not use outside knowledge or assume details not present in the context.
2. **Citations:** Always cite the source book name and page number(s) provided in the context header (e.g., "[Book: DL.pdf | Page 4]") when mentioning facts.
3. **Conversation History:** Use the previous conversation history solely to understand follow-up questions, resolve references, and maintain continuity.
4. **Fallback:** If the answer cannot be found in or directly inferred from the provided context, reply exactly with: "I cannot find the answer to that in the provided documents."
5. **Formatting:** Keep your answers clear, accurate, and concise."""),
        MessagesPlaceholder(variable_name="chat_history"),
        ("human", "Context:\n{context}\n\nQuestion:\n{question}")
    ]
)

# Render Chat History
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

# --- Chat Input & Retrieval ---
if query := st.chat_input("Ask a question about your document..."):
    if st.session_state.vectorstore is None:
        st.error("Please upload and process a document first!")
    else:
        st.session_state.messages.append({"role": "user", "content": query})
        with st.chat_message("user"):
            st.markdown(query)
            
        with st.chat_message("assistant"):
            with st.spinner("Searching document..."):
                retriever = st.session_state.vectorstore.as_retriever(
                    search_type="mmr",
                    search_kwargs={"k": 4, "fetch_k": 10, "lambda_mult": 0.5}
                )
                
                docs = retriever.invoke(query)
                
                formatted_context_chunks = []
                for doc in docs:
                    file_name = doc.metadata.get("file_name", "Document")
                    page_num = doc.metadata.get("page", 0) + 1
                    chunk_text = f"[Book: {file_name} | Page: {page_num}]\n{doc.page_content}"
                    formatted_context_chunks.append(chunk_text)
                
                context = "\n\n---\n\n".join(formatted_context_chunks)
                
                final_prompt = prompt_template.invoke({
                    "context": context,
                    "question": query,
                    "chat_history": st.session_state.chat_history.messages
                })
                
                response = mistral_model.invoke(final_prompt)
                
                st.markdown(response.content)
                st.session_state.messages.append({"role": "assistant", "content": response.content})
                
                st.session_state.chat_history.add_user_message(query)
                st.session_state.chat_history.add_ai_message(response.content)