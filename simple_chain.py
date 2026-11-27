from langchain_google_genai import ChatGoogleGenerativeAI
from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser

load_dotenv()

model= ChatGoogleGenerativeAI(model= 'gemini-3.5-flash-lite')

parser= StrOutputParser()

prompt= PromptTemplate(
    template= 'Generate brief summary for following topic \n {topic}',
    input_variables= ['topic']
)

chain= prompt | model | parser

result= chain.invoke({'topic': 'Indian Cricket Team'})
print(result)