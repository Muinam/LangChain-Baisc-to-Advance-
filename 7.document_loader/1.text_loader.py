from langchain_community.document_loaders import TextLoader
from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from dotenv import load_dotenv
import os

load_dotenv()
api_key = os.getenv("HUGGINGFACEHUB_API_KEY")

model = ChatHuggingFace(
    llm = HuggingFaceEndpoint(
        repo_id='openai/gpt-oss-20b',
        task='text-generation',
        huggingfacehub_api_token=api_key,
        temperature=0.5,
        max_new_tokens=20,
    )
)

prompt= PromptTemplate(
    template='Write a summary for the following \n{poem}',
    input_variables=['poem']
)

parser = StrOutputParser()


# loader = TextLoader(r'C:\Users\INAM\Desktop\Langchain_Model\7.document_loader\cricket_poem_funny.txt')
loader = TextLoader(r'C:\Users\INAM\Desktop\Langchain_Model\7.document_loader\cricket_poem_funny.txt', encoding='utf-8')
# loader = TextLoader("cricket_poem_funny.txt", encoding='utf-8') 

doc = loader.load()
print(doc)
print(type(doc))
print(len(doc))
print(doc[0])
print(doc[0].page_content)
print(doc[0].metadata)

chain = prompt| model| parser
print(chain.invoke({'poem':doc[0].page_content}))