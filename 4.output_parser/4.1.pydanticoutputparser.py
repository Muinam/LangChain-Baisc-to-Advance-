from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint
from dotenv import load_dotenv
import os
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import PydanticOutputParser
from pydantic import BaseModel, Field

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

class Person(BaseModel):
    name:str = Field(description="The name of the person")
    age:int = Field(ag=18, description="The age of the person")
    city:str = Field(description="The city where the person belongs to")
    
parser = PydanticOutputParser(pydantic_object=Person)

template = PromptTemplate(
    template='Generate a name, age and city of the fictional {place} person\n {format_instructions}',
    input_variables=["place"],
    partial_variables={"format_instructions": parser.get_format_instructions()}
)


# Without chain
# prompt = template.invoke({"place": "Pakistan"})
# result = model.invoke(prompt)
# final_result = parser.parse(result.content)
# print(final_result)


# With chain
chain = template | model | parser
result = chain.invoke({"place": "England"})
print(result)