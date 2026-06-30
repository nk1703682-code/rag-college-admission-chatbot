import os

from groq import Groq, AuthenticationError
from dotenv import find_dotenv, load_dotenv

load_dotenv(find_dotenv())

MODEL = "llama-3.3-70b-versatile"

api_key = os.getenv("GROQ_API_KEY")
openai_key = os.getenv("OPENAI_API_KEY")

if api_key:
    client = Groq(api_key=api_key)
    provider = "groq"
elif openai_key:
    try:
        import openai
    except ImportError as exc:
        raise RuntimeError(
            "OPENAI_API_KEY is set but the openai package is not installed. "
            "Install it with `pip install openai`."
        ) from exc

    openai.api_key = openai_key
    client = openai
    provider = "openai"
else:
    raise RuntimeError(
        "No API key configured. Set GROQ_API_KEY or OPENAI_API_KEY in your environment or .env file."
    )

def ask_llm(prompt):
    if provider == "groq":
        try:
            response = client.chat.completions.create(
                model=MODEL,
                messages=[
                    {
                        "role": "user",
                        "content": prompt
                    }
                ]
            )
        except AuthenticationError as exc:
            raise RuntimeError(
                "Groq authentication failed. Check GROQ_API_KEY in your environment or .env file. "
                "If the key is invalid or expired, replace it with a valid Groq API key."
            ) from exc

        return response.choices[0].message.content

    if provider == "openai":
        try:
            response = client.ChatCompletion.create(
                model=MODEL,
                messages=[
                    {
                        "role": "user",
                        "content": prompt
                    }
                ]
            )
        except Exception as exc:
            if exc.__class__.__name__ == "AuthenticationError":
                raise RuntimeError(
                    "OpenAI authentication failed. Check OPENAI_API_KEY in your environment or .env file. "
                    "If the key is invalid or expired, replace it with a valid OpenAI API key."
                ) from exc
            raise

        return response.choices[0].message.content

    raise RuntimeError("Unsupported LLM provider configured.")