from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from dotenv import load_dotenv
import os
from langchain.schema.runnable import RunnableSequence, RunnableParallel, RunnablePassthrough, RunnableLambda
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

prompt = PromptTemplate(
    template='Write a funny joke about the {topic}',
    input_variables=['topic']
)

parser = StrOutputParser()
joke_gen_chain = RunnableSequence(prompt, model, parser)

def word_count(text):       # manually created the funtion and add in langchain pipeline
    return len(text.split())

parallel_chain = RunnableParallel({
    'jokes': RunnablePassthrough(),
    'word_count': RunnableLambda(word_count) # function add in langchain using runnable lambda
})

final_chain = RunnableSequence(joke_gen_chain, parallel_chain)

result = final_chain.invoke({'topic':'Ai'})
print(result)

final_result = """{}\nWord count {}""".format(result['jokes'], result['word_count'])
print(final_result)