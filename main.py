from dotenv import load_dotenv
from langchain_mistralai import ChatMistralAI
from langchain_groq import ChatGroq

load_dotenv()

mistral_model = ChatMistralAI(
    model="mistral-large-latest"
)

groq_model = ChatGroq(
    model="llama-3.3-70b-versatile"
)

result1 = mistral_model.invoke("Hello Mistral")
result2 = groq_model.invoke("Hello Groq")

print(result1.content)

print("-------------------------")

print(result2.content)