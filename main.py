from dotenv import load_dotenv
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import (
    RunnableLambda,
    RunnableParallel,
    RunnablePassthrough,
)
from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint

from app.chunking import create_chunks
from app.embeddings import create_vector_store
from app.loader import get_youtube_transcript
from langchain.messages import HumanMessage, AIMessage, SystemMessage

load_dotenv()


def format_docs(docs):
    return "\n\n".join(doc.page_content for doc in docs)


video_id = "KuXjwB4LzSA"

text = get_youtube_transcript(video_id)
chunks = create_chunks(text)
vector_store = create_vector_store(chunks)

retriever = vector_store.as_retriever(
    search_type="similarity",
    search_kwargs={"k": 4},
)

chat_history = [
    SystemMessage(
        content="You are a helpful assistant for answering questions about YouTube videos."
    )
]

prompt = PromptTemplate.from_template(
"""
Use the retrieved transcript snippets and previous conversation to answer.

If the answer depends on context from prior messages, use chat history.

Context:
{context}

Question and Chat History:
{question}
"""
)

llm = HuggingFaceEndpoint(
    repo_id="meta-llama/Llama-3.1-8B-Instruct",
    task="text-generation",
    temperature=0.5,
)

model = ChatHuggingFace(llm=llm)

rag_chain = (
    RunnableParallel(
        context=retriever | RunnableLambda(format_docs),
        question=RunnablePassthrough(),
    )
    | prompt
    | model
    | StrOutputParser()
)

while True:
    question = input("\nYou: ")

    if question.lower() in ["exit", "quit"]:
        break

    chat_history.append(HumanMessage(content=question))

    history_text = "\n".join(
        [
            f"System: {msg.content}" if isinstance(msg, SystemMessage)
            else f"User: {msg.content}" if isinstance(msg, HumanMessage)
            else f"Assistant: {msg.content}"
            for msg in chat_history
        ]
    )

    full_question = f"""
Chat History:
{history_text}

Current Question:
{question}
"""

    # Retrieves NEW context every prompt
    answer = rag_chain.invoke(full_question)

    print("\nAI:", answer)

    # Save response
    chat_history.append(AIMessage(content=answer))