from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint
from langchain.prompts import PromptTemplate
from dotenv import load_dotenv
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableParallel


load_dotenv()

llm1 = HuggingFaceEndpoint(
    repo_id= "Qwen/Qwen2.5-7B-Instruct",
    task="text-generation",
    temperature = 0.1,
)

model = ChatHuggingFace(llm = llm1)

llm2 = HuggingFaceEndpoint(
    repo_id = "Qwen/Qwen2.5-7B-Instruct",
    task= "text-generation",
    temperature = 0.1,
)

model2 = ChatHuggingFace(llm = llm2)

prompt1 = PromptTemplate(
    template = "generate a notes on given report of text {text}",
    input_variables = ['text']

)
prompt2 = PromptTemplate(
    template = "generate a 5 quize question on given text {text}",
    input_variable = ['text']
)

prompt3 = PromptTemplate(
    template= 'merge this all notes and quize questions togather in onoe document, {notes} {quize}',
    input_variables = ['notes' , 'quize']
)

parser = StrOutputParser()

perellal_chain = RunnableParallel({
    "notes" : prompt1 | model | parser,
    "quize" : prompt2 | model2 | parser}
)

merze_chain = prompt3 | model | parser

chain = perellal_chain | merze_chain

text = r"""Linear regression is a fundamental statistical and machine learning technique used to model the linear relationship between a dependent variable (the outcome or target) and one or more independent variables (the predictors or features).  It works by fitting a straight line—or a hyperplane in multiple dimensions—to observed data points, aiming to minimize the difference between predicted and actual values, typically using the least squares method. 

The model is primarily used for two purposes: prediction and explanation.  In predictive analytics, it forecasts continuous numeric outcomes, such as estimating sales based on advertising spend or predicting house prices based on square footage. In explanatory research, it helps quantify the strength of the relationship between variables and determine which predictors significantly influence the outcome, while accounting for potential outliers or lurking variables. 

Key components of linear regression include:

Simple Linear Regression: Involves one independent variable and one dependent variable, represented by the equation $Y = \beta_0 + \beta_1X + \epsilon$. 
Multiple Linear Regression: Involves two or more independent variables to predict a single dependent variable. 
Coefficients: The slope ($\beta_1$) indicates the change in the dependent variable for a one-unit increase in the independent variable, while the intercept ($\beta_0$) is the expected value of Y when X is zero.
Assumptions: The analysis relies on assumptions such as linearity, normality of residuals, homoscedasticity (equal variance), and lack of multicollinearity among predictors. """

result = chain.invoke({"text": text})

print(result)

chain.get_graph().print_ascii()