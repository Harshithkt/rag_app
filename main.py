from dotenv import load_dotenv

from langchain_community.vectorstores import Chroma
from langchain_mistralai import ChatMistralAI, MistralAIEmbeddings
from langchain_core.prompts import ChatPromptTemplate

load_dotenv()


# EMBEDDING MODEL


embedding_model = MistralAIEmbeddings()


# LOAD EXISTING CHROMA DATABASE

vectorstore = Chroma(
    persist_directory="db",
    embedding_function=embedding_model
)


# CREATE RETRIEVER

retriever = vectorstore.as_retriever(
    search_type="mmr",
    search_kwargs={
        "k": 3,
        "lambda_mult": 0.5,
        "fetch_k": 10
    }
)



# INITIALIZE MISTRAL LLM

llm = ChatMistralAI(
    model="mistral-small-2506"
)


# CREATE PROMPT TEMPLATE

template = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            """
You are a helpful assistant that answers questions
using only the provided context.

If the answer cannot be found in the context,
say "I don't know based on the provided document."

Do not make up information.
"""
        ),

        (
            "human",
            """
Context:

{context}


Question:

{question}
"""
        )
    ]
)


print("RAG system initialized.")
print("Type '0' to quit the program.")


# CHAT LOOP

while True:

    question = input("\nEnter your question: ")

    if question == "0":
        print("Exiting the program.")
        break


    # RETRIEVE RELEVANT DOCUMENTS

    docs = retriever.invoke(question)


    # BUILD CONTEXT
    context = "\n\n".join(
        doc.page_content
        for doc in docs
    )

    # FORMAT PROMPT
    final_prompt = template.invoke(
        {
            "context": context,
            "question": question
        }
    )


    # CALL MISTRAL MODEL
    response = llm.invoke(final_prompt)

    # PRINT ANSWER
    print("\nAnswer:")
    print(response.content)