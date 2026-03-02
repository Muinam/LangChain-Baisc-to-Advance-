from langchain_community.document_loaders import PyPDFLoader

loader = PyPDFLoader(r'C:\Users\INAM\Desktop\Langchain_Model\7.document_loader\ml.pdf')
docs = loader.load()
print(docs)
print(len(docs))
print(docs[0].page_content)
print(docs[1].metadata)
