import src.retriever
from src.prompt import build_prompt
from src.llm import ask_llm

def chatbot(question):

    docs = src.retriever.retrieve(question)

    context = "\n\n".join(docs)

    prompt = build_prompt(
        context,
        question
    )

    return ask_llm(prompt)