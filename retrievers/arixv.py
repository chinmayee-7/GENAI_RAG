# 1st do --> 
# - pip install legacy-cgi --> legacy-cgi (2.6.4)
# - pip install --upgrade feedparser --> feedparser (6.0.12)
# - pip install arxiv --> arxiv (2.1.0)

from langchain_community.retrievers import ArxivRetriever

# Create the retriever

retriever = ArxivRetriever(
    load_max_docs = 2,      # Number of papers to retrieve
    load_all_available_meta = True  # Load extra metadata (author, title, etc.)
)

# Query ArXiv

docs = retriever.invoke("large language models")

# Print the retrieved results

for i, doc in enumerate(docs):
    print(f"\n--- Result {i+1} ---")
    print("Title:", doc.metadata.get("Title"))
    print("Authors:", doc.metadata.get("Authors"))
    print("Summary Snippet:", doc.page_content[:500])  # Print first 500 characters