from dotenv import load_dotenv
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_mistralai import ChatMistralAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_community.document_loaders import TextLoader,PyMuPDFLoader
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

load_dotenv()

embedding_model = HuggingFaceEmbeddings(model_name = "all-MiniLM-L6-v2")

#Vector DB
vector_store = Chroma(

    embedding_function = embedding_model,
    persist_directory = "chroma_db"
)

#Loading retriever
retriever = vector_store.as_retriever(

    search_type = 'mmr',
    search_kwargs = {
        "k" : 4,
        "fetch_k" : 10,
        "lambda_mult" : 0.5
    }
)

#LLM model
llm = ChatMistralAI(model = "mistral-large-latest")

#prompt template
prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            """
               You are a helpful AI assistant.
               Use ONLY the provided context to answer the question.
               If the answer is not present in the context,
               say: "I could not find the answer in the document."
            """
        ),

        (
            "human",
            """
               Context:{context}
               Question:{question}
            """
        )
    ]
)

print("RAG SYSTEM CREATED ")

print("PRESS 0 TO EXIT ")

while True:
    query = input("YOU : ")
    if query == 0:
        break

    docs = retriever.invoke(query)

    context = "\n\n".join(
        [doc.page_content for doc in docs]
    )

    final_prompt = prompt.invoke({
        "context" : context,
        "question" : query
    })

    response = llm.invoke(final_prompt)
    print(f"\n AI : {response.content}")