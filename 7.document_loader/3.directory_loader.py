from langchain_community.document_loaders import DirectoryLoader, PyPDFLoader

loader = DirectoryLoader(
    path=r'C:\Users\INAM\Desktop\Langchain_Model\7.document_loader\book',
    glob='*.pdf',
    loader_cls=PyPDFLoader)

# doc = loader.load() # only apply on some data file
doc = loader.lazy_load() # work on multiple file 25-100 very quik to load in memory

for document in doc:
    print(document.metadata)


# print(len(doc))
# print(doc[60].page_content)
