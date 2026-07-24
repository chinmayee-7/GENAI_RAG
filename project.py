from dotenv import load_dotenv
from langchain_mistralai import ChatMistralAI
from langchain_core.prompts import ChatPromptTemplate
# from langchain_community.document_loaders import TextLoader
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

load_dotenv()

data = PyPDFLoader("document_loader/deeplearning.pdf")
docs = data.load()

splitter = RecursiveCharacterTextSplitter(
    chunk_size = 1000,
    chunk_overlap = 200
)

chunks = splitter.split_documents(docs)

temp = ChatPromptTemplate.from_messages([
    ("system", "You are the Ai that summarizes the text"),
    ("human", "{data}")
])

model = ChatMistralAI(model="mistral-large-latest")

prompt = temp.format_messages(data=docs)

result = model.invoke(prompt)
print(result.content)