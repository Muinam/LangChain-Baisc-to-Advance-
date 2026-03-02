from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint
from dotenv import load_dotenv
import os
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser

load_dotenv()
api_key = os.getenv("HUGGINGFACEHUB_API_KEY")
llm = HuggingFaceEndpoint(
    repo_id='openai/gpt-oss-20b',
    task='text-generation',
    huggingfacehub_api_token=api_key,
    temperature=0.5,
    max_new_tokens=20,
)

model = ChatHuggingFace(llm=llm)

template1 = PromptTemplate(template="Write a detailed report on the {topic}",
               input_variables=["topic"])

template2 = PromptTemplate(template="Write a 5 line summary of the {text}",
               input_variables=["text"])


parser = StrOutputParser()

chain = template1 |model |parser | template2 |model |parser

result = chain.invoke({"topic": "Black Hole"})
print(result)