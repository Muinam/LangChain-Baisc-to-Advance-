from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint
from dotenv import load_dotenv
import os
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import JsonOutputParser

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

parser = JsonOutputParser()

template = PromptTemplate(template="Give me the name, age and city of the fictional person \n {format_instructions}",
               input_variables=[],
               partial_variables={"format_instructions": parser.get_format_instructions()}
)

# with chain
chain = template| model | parser
result = chain.invoke({})
print(result)


# With out chain
# prompt = template.format()
# result = model.invoke(prompt)

# final_result = parser.parse(result.content)
# print(final_result)
# print(type(final_result))

