from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint
from langchain.prompts import PromptTemplate
from dotenv import load_dotenv
from langchain_core.output_parsers import StrOutputParser, PydanticOutputParser
from langchain_core.runnables import RunnableParallel, RunnableBranch , RunnableLambda
from typing import Literal
from pydantic import BaseModel, Field


class senti(BaseModel):
    sentiment : Literal['positive', 'negative'] = Field(description = "sentiment of the feedback")

load_dotenv()

llm = HuggingFaceEndpoint(
    repo_id = "Qwen/Qwen2.5-7B-Instruct",
    task = "text-generation",
    temperature = 0.1,
)
parser1 = StrOutputParser()
model = ChatHuggingFace(llm = llm)
parser = PydanticOutputParser(pydantic_object=senti)
prompt = PromptTemplate(
    template = "find the sentiment fo the feedback {feed} \n, {format_instruction}",
    input_variable = ['feed'],  
    partial_variables = {
        "format_instruction" : parser.get_format_instructions()
    }

)

pos_tem = PromptTemplate(
    template= "give me appropiate reply for this positive feedback {feed}",
    input_variable = ['feed']
)

neg_tem = PromptTemplate(
    template= "give me appropiate reply for this negative feedback {feed}",
    input_variable = ['feed']
)

finder_chain = prompt | model | parser 

condi_chain = RunnableBranch(
    (lambda x : x.sentiment == "positive", pos_tem | model | parser1),
    (lambda x : x.sentiment == 'negative', neg_tem | model | parser1),
    RunnableLambda(lambda x : "Invalid feedback")

)

final_chain = finder_chain | condi_chain 

result = final_chain.invoke({"feed" : "this is amazing website"})
print(result)

result = final_chain.invoke({"feed" : "the app is not working as expected"})
print(result)