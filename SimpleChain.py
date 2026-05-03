from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint
from langchain.prompts import PromptTemplate
from dotenv import load_dotenv
from langchain_core.output_parsers import StrOutputParser , JsonOutputParser
from langchain.output_parsers import StructuredOutputParser, ResponseSchema

load_dotenv()
schema = [
    ResponseSchema(name="fact1", description="1st fact about black hole"),
    ResponseSchema(name="fact2", description="2nd fact about black hole"),
    ResponseSchema(name="fact3", description="3rd fact about black hole"),
    ResponseSchema(name="fact4", description="4th fact about black hole"),
    ResponseSchema(name="fact5", description="5th fact about black hole"),
]
parser = StructuredOutputParser.from_response_schemas(schema)

llm = HuggingFaceEndpoint(
    repo_id= "Qwen/Qwen2.5-7B-Instruct",
    task="text-generation",
    temperature = 0.1,
)

model = ChatHuggingFace(llm = llm)
template = PromptTemplate(
    template = "write 5 fact about {topic} \n {format_instruction}",
    input_variables = ['topic'],
    partial_variables={
        "format_instruction": parser.get_format_instructions(),
    }
)

chain = template | model | parser 
print(chain.invoke({'topic' : "black hole"}))