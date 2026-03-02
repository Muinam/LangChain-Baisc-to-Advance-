from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint
from dotenv import load_dotenv
import os
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser, PydanticOutputParser 
from pydantic import BaseModel, Field
from typing import Literal

from langchain.schema.runnable import RunnableParallel, RunnableBranch, RunnableLambda


load_dotenv()
api_key = os.getenv("HUGGINGFACEHUB_API_KEY")

llm1 = HuggingFaceEndpoint(
    repo_id='openai/gpt-oss-20b',
    task='text-generation',
    huggingfacehub_api_token=api_key,
    temperature=0.5,
    max_new_tokens=20,
)
model = ChatHuggingFace(llm=llm1)



class feedback(BaseModel):
    sentiment: Literal['positive', 'negative'] = Field(description='Give the feedback of the sentiment')


parser = StrOutputParser()
parser2 = PydanticOutputParser(pydantic_object=feedback)


prompt = PromptTemplate(
    template= "Classify the sentiment of the following feedback text into positive and negative \n{text} \n {format_instructions}",
    input_variables=['text'],
    partial_variables={'format_instructions':parser2.get_format_instructions()}
)

prompt2 = PromptTemplate(
    template="Write a appropriate response to this positive feedback: \n{feedback}",
    input_variables=['feedback']
)

prompt3 = PromptTemplate(
    template='Write a appropriate response to this negative feedback: \n{feedback}',
    input_variables=['feedback']
)

classifier_chain = prompt | model | parser2

branch_chain = RunnableBranch(
    (lambda x:x.sentiment == 'positive', prompt2|model|parser),
    (lambda x:x.sentiment == 'negative', prompt3|model|parser),
    RunnableLambda(lambda x: "Could not find the sentiment")
)

chain = classifier_chain | branch_chain
result = chain.invoke({"text": "This is the disgusting smartphone in all over the world"})
print(result)

chain.get_graph().print_ascii()
