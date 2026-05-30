from mlx_use import MLXLLM
from rag_engine import search_documents


# Load local Qwen model
llm = MLXLLM()

print("RAG Chat Ready")


while True:

    question = input("\nYou: ")

    if question.lower() == "exit":
        break


    # Search your dataset
    context = search_documents(question)

    print("\n[Retrieved Context]")
    print(context)


    # Final prompt for LLM
    final_prompt = f"""
Use the context below to answer.

Context:
{context}

Question:
{question}
"""

    # Ask model
    response = llm.invoke(final_prompt)

    print("\nAI:", response)