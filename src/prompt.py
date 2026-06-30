def build_prompt(context, question):

    return f"""

You are a helpful AI assistant.

Answer only using the provided context.

Context:

{context}

Question:

{question}

Answer:

"""