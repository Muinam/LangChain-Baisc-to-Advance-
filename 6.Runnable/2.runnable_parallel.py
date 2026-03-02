from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from dotenv import load_dotenv
import os
from langchain.schema.runnable import RunnableSequence, RunnableParallel
load_dotenv()
api_key = os.getenv("HUGGINGFACEHUB_API_KEY")

model1 = ChatHuggingFace(
    llm = HuggingFaceEndpoint(
    repo_id='openai/gpt-oss-20b',
    task='text-generation',
    huggingfacehub_api_token=api_key,
    temperature=0.5,
    max_new_tokens=20,
))

model2 = ChatHuggingFace(
    llm = HuggingFaceEndpoint(
    repo_id='openai/gpt-oss-20b',
    task='text-generation',
    huggingfacehub_api_token=api_key,
    temperature=0.5,
    max_new_tokens=20,
))


prompt1 = PromptTemplate(
    template='Create a tweet about the {topic}',
    input_variables=['topic']
)

prompt2 = PromptTemplate(
    template='create the linkdin post about the {topic}',
    input_variables=['topic']
)

parser = StrOutputParser()

chain = RunnableParallel({
    'tweet': RunnableSequence(prompt1, model1, parser),
    'linkdin': RunnableSequence(prompt2, model2, parser)
})

result = chain.invoke({'topic':'AI'})
print(result)

print(result["tweet"])     # sirf tweet
print(result["linkdin"])   # sirf LinkedIn post
