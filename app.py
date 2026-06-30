import src.chatbot

print("=" * 50)
print("RAG AI Assistant")
print("=" * 50)

while True:

    question = input("\nYou : ")

    if question.lower() == "exit":
        break

    answer = src.chatbot.chatbot(question)
 
    print("\nAssistant :", answer)