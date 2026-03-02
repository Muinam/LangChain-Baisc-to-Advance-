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

prompt = PromptTemplate(
    template='Generate the 5 interesting facts about {topic}',
    input_variables=["topic"]
)

parser = StrOutputParser()

chain = prompt|model|parser
result = chain.invoke({"topic": "Pak Army"})

print(result)

chain.get_graph().print_ascii()