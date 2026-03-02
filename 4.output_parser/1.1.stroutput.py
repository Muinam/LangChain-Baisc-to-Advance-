from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint
from dotenv import load_dotenv
import os
from langchain_core.prompts import PromptTemplate

load_dotenv()
api_key = os.getenv("HUGGINGFACEHUB_API_KEY")
llm = HuggingFaceEndpoint(
    repo_id='Qwen/Qwen3-235B-A22B-Instruct-2507',
    task='text-generation',
    huggingfacehub_api_token=api_key,
    temperature=0.5,
    max_new_tokens=20,
)

model = ChatHuggingFace(llm=llm)

# Prompt 1 --- what topic is search
template = PromptTemplate(
    template="Write a detailed report on the {topic}",
    input_variables=["topic"]
)

# prompt 2 --- write a summary
template2 = PromptTemplate(
    template="Write a 4 to 5 line summary of the {text}",
    input_variables=["text"]
)

prompt1 = template.invoke({"topic": "Black Hole"})
result1 = model.invoke(prompt1)

prompt2 = template2.invoke({"text": result1.content})
result2 = model.invoke(prompt2)

print(result2.content)