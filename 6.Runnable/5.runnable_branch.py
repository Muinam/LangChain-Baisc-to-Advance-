from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from dotenv import load_dotenv
import os
from langchain.schema.runnable import RunnableSequence, RunnableParallel, RunnablePassthrough, RunnableLambda, RunnableBranch
load_dotenv()
api_key = os.getenv("HUGGINGFACEHUB_API_KEY")

#--------------prompt------------
prompt1 = PromptTemplate(
    template='Write a report on \n{topic}',
    input_variables=['topic']
)

prompt2 = PromptTemplate(
    template='Summarize the following input\n{input}',
    input_variables=['input']
)

#--------model----------
model = ChatHuggingFace(
    llm = HuggingFaceEndpoint(
    repo_id='openai/gpt-oss-20b',
    task='text-generation',
    huggingfacehub_api_token=api_key,
    temperature=0.5,
    max_new_tokens=20,
))
#-----------parser----
parser = StrOutputParser()

rep_gen_chain = RunnableSequence(prompt1, model, parser)

wrap_text = RunnableLambda(lambda x: {'input':x})

branch_chain = RunnableBranch(
    (lambda x: len(x.split())>500, RunnableSequence(wrap_text, prompt2, model, parser)),
    RunnablePassthrough()
)

final_chain = RunnableSequence(rep_gen_chain, branch_chain)
print(final_chain.invoke({'topic': 'Pakistan economy'}))