from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from dotenv import load_dotenv
import os
from langchain.schema.runnable import RunnableSequence, RunnableParallel, RunnablePassthrough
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
    template='Create a joke about the {topic}',
    input_variables=['topic']
)

prompt2 = PromptTemplate(
    template='generate the explanation of joke {topic}',
    input_variables=['topic']
)

parser = StrOutputParser()
joke_gen_chain = RunnableSequence(prompt1, model, parser)

parallel_chain = RunnableParallel({
    'joke': RunnablePassthrough(),
    'explanation' : RunnableSequence(prompt2, model, parser)
})

final_chain = RunnableSequence(joke_gen_chain, parallel_chain)

result = final_chain.invoke({'topic':"cricket"})
print(result)
print('---Jokes---------\n',result['joke'])
print('===Explanation=======\n', result['explanation'])