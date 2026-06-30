# College Admission Chatbot

This project is a RAG-powered AI assistant for college admission guidance.

## Setup

1. Create a Python virtual environment and activate it.
2. Install dependencies:

   ```bash
   pip install -r requirements.txt
   ```

3. Create a `.env` file in the project root with one of the following keys:

   ```env
   GROQ_API_KEY=your_groq_api_key_here
   ```

   or:

   ```env
   OPENAI_API_KEY=your_openai_api_key_here
   ```

4. Run the chatbot:

   ```bash
   python app.py
   ```

## Behavior

- The app prefers `GROQ_API_KEY` when both keys are present.
- If `GROQ_API_KEY` is missing, it falls back to `OPENAI_API_KEY`.
- If neither key is set, the app raises a clear configuration error.
- The `.env` file is loaded automatically using `python-dotenv`.

## Notes

- The default dependency list now includes `openai`, so no extra package install is required after `pip install -r requirements.txt`.
- If you choose to use `OPENAI_API_KEY`, make sure the key is valid and not expired.
