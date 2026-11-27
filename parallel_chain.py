from langchain_google_genai import ChatGoogleGenerativeAI
from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableParallel

load_dotenv()

model = ChatGoogleGenerativeAI(model="gemini-3.5-flash-lite")
parser = StrOutputParser()

prompt1 = PromptTemplate(
    template="Generate a detailed description of the following:\n{subject}",
    input_variables=["subject"],
    validate_template=True,  # Catches variable typos immediately
)

prompt2 = PromptTemplate(
    template="Generate a Quiz of 10 Q&A on the following:\n{subject}",
    input_variables=["subject"],
    validate_template=True,
)

prompt3 = PromptTemplate(
    template="Merge the detailed description and the Quiz into a single document one after another.\n\nDescription:\n{description}\n\nQuiz:\n{quiz}",
    input_variables=["description", "quiz"],
    validate_template=True,
)

parallel_chain = RunnableParallel({
    "description": prompt1 | model | parser,
    "quiz": prompt2 | model | parser,
})

merge_chain= prompt3 | model | parser

chain= parallel_chain | merge_chain

result= chain.invoke({"subject": "LanChain"})

print(result)