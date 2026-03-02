from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint
from dotenv import load_dotenv
import os
from langchain_core.prompts import ChatPromptTemplate
from langchain.schema.runnable import RunnableParalle
load_dotenv()
api_key = os.getenv("HUGGINGFACEHUB_API_KEY")

llm = HuggingFaceEndpoint(
    repo_id='openai/gpt-oss-20b',
    task="conversational",
    huggingfacehub_api_token=api_key,
    max_new_tokens=20,
    temperature=0.5
)
model = ChatHuggingFace(llm=llm)
prompt = ChatPromptTemplate.from_messages({
    ('system',"You are a blog title generator."),
    ('human', 'Suggest a catchy blog title about {topic}')
})


chain = prompt | model

topic = input('Enter your topic name:- ')
result = chain.invoke({'topic':topic})
print(result)