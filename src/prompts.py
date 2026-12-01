from langchain_core.prompts import PromptTemplate

prompt_template = """
You are an expert at creating questions based on economic and banking reports.
Your goal is to prepare a student or analyst for their exam and interviews.
You do this by asking questions about the text below:

------------
{text}
------------

Create questions that will prepare the reader for their exams.
Make sure not to lose any important information.

QUESTIONS:
"""

prompt = PromptTemplate(template=prompt_template, input_variables=["text"])

from langchain_core.prompts import PromptTemplate

refine_template = """
You are an expert at creating practice questions based on economic and banking reports.
Your goal is to help a student or analyst prepare for their exam and interviews.
We have received some practice questions to a certain extent: {existing_answer}.
We have the option to refine the existing questions or add new ones
(only if necessary) with some more context below.
------------
{text}
------------

Given the new context, refine the original questions in English.
If the context is not helpful, please provide the original questions.
QUESTIONS:
"""

refine_prompt = PromptTemplate(
    template=refine_template,
    input_variables=["existing_answer", "text"]
)