from langchain_community.document_loaders import WebBaseLoader

url = "https://www.apple.com/in/macbook-air/"

loader = WebBaseLoader(url)

docs = loader.load()

print(docs[0].page_content)