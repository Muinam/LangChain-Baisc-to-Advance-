from langchain_community.document_loaders import WebBaseLoader

url = 'https://python.langchain.com/docs/integrations/document_loaders/web_base/'
loader = WebBaseLoader(url)

doc = loader.load()
print(len(doc))
print(doc[0].page_content)