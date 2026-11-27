from typing import Literal
from dotenv import load_dotenv
from pydantic import BaseModel, Field
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser, PydanticOutputParser
from langchain_core.runnables import RunnableBranch, RunnableLambda

load_dotenv()

model = ChatGoogleGenerativeAI(model="gemini-3.5-flash-lite")
parser1 = StrOutputParser()


class Umpire(BaseModel):
    decision: Literal["out", "not out"] = Field(
        description="The on-field umpire's decision on the appeal: either 'out' or 'not out'"
    )


parser2 = PydanticOutputParser(pydantic_object=Umpire)

prompt1 = PromptTemplate(
    template=(
        "The ball hits the pad and the bowler appeals. "
        "Classify the on-field umpire's decision as 'out' or 'not out' based on this commentary:\n"
        "{onfield_umpire_decision}\n{format_instruction}"
    ),
    input_variables=["onfield_umpire_decision"],
    partial_variables={"format_instruction": parser2.get_format_instructions()},
    validate_template=True,
)

prompt2 = PromptTemplate(
    template=(
        "The on-field umpire gave the batsman '{decision}'. "
        "Write a short cricket commentary describing the batsman taking a DRS review."
    ),
    input_variables=["decision"],
    validate_template=True,
)

prompt3 = PromptTemplate(
    template=(
        "The on-field umpire gave the batsman '{decision}'. "
        "Write a short cricket commentary describing the batsman skipping DRS and getting ready for the next ball."
    ),
    input_variables=["decision"],
    validate_template=True,
)

decision_chain = prompt1 | model | parser2

# Cleanly extract the string value from the Umpire Pydantic object
extract_decision = RunnableLambda(lambda x: {"decision": x.decision})

review_chain = RunnableBranch(
    (lambda x: x.decision == "out", extract_decision | prompt2 | model | parser1),
    (lambda x: x.decision == "not out", extract_decision | prompt3 | model | parser1),
    RunnableLambda(lambda x: "Umpire's call"),
)

chain = decision_chain | review_chain

# Test 1: Given OUT -> runs prompt2 (DRS Review branch)
out_result = chain.invoke(
    {"onfield_umpire_decision": "The umpire raised his finger against the batsman"}
)
print("OUT CASE:\n", out_result)

# Test 2: Given NOT OUT -> runs prompt3 (Play-On branch)
not_out_result = chain.invoke(
    {"onfield_umpire_decision": "The umpire shook his head in favor of the batsman"}
)
print("\nNOT OUT CASE:\n", not_out_result)