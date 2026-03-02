from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint
from dotenv import load_dotenv
import os
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
load_dotenv()
api_key = os.getenv("HUGGINGFACEHUB_API_KEY")

prompt1 = PromptTemplate(
    template="Generate the detailed report on the {topic}",
    input_variables=['topic']
)

prompt2 = PromptTemplate(
    template="Generate the 5 pointer of summary of the text \n {text}",
    input_variables=['text']
)

llm = HuggingFaceEndpoint(
    repo_id='openai/gpt-oss-20b',
    task='text-generation',
    huggingfacehub_api_token=api_key,
    temperature=0.5,
    max_new_tokens=20,
)

model = ChatHuggingFace(llm=llm)

parser = StrOutputParser()

chain = prompt1 | model | parser | prompt2 | model | parser

result = chain.invoke({'topic': 'what is Bureaucracy in Pakistan'})
print(result)