from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from dotenv import load_dotenv
import os
from langchain.schema.runnable import RunnableSequence
load_dotenv()
api_key = os.getenv("HUGGINGFACEHUB_API_KEY")

model = ChatHuggingFace(
    llm = HuggingFaceEndpoint(
    repo_id='openai/gpt-oss-20b',
    task='text-generation',
    huggingfacehub_api_token=api_key,
    temperature=0.5,
    max_new_tokens=20,
))
prompt1 = PromptTemplate(
    template='Create the joke about the {topic}',
    input_variables=['topic']
)

parser = StrOutputParser()
# chain = RunnableSequence(prompt,llm, parser) # This function is not working the 0.3.27 version of langchain

prompt2 = PromptTemplate(
    template='Explain the following joke {text}',
    input_variables=['text']
)

chain = prompt1| model| parser| prompt2| model| parser

print(chain.invoke({'topic':'AI'}))