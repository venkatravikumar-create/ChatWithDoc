import os
from dotenv import load_dotenv

from langchain_community.document_loaders import PyPDFLoader, WebBaseLoader
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain.chat_models import init_chat_model

load_dotenv()
api_key = os.getenv("GEMINI_API_KEY")

model = init_chat_model(
    "google_genai:gemini-3.5-flash-lite",
    api_key=api_key,
)

embedding_model = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-mpnet-base-v2"
)

vector_store = Chroma(
    collection_name="docuchat",
    embedding_function=embedding_model,
    persist_directory="./chroma_langchain_db",
)

text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=200,
    add_start_index=True,
)


# ---------- Adding content (3 ways) ----------
def add_to_store(docs):
    splits = text_splitter.split_documents(docs)
    vector_store.add_documents(documents=splits)
    print(f"Added {len(splits)} chunks.")


def add_pdf(file_path):
    docs = PyPDFLoader(file_path).load()
    add_to_store(docs)


def add_url(url):
    docs = WebBaseLoader(web_paths=[url]).load()
    add_to_store(docs)


def add_text(text):
    docs = [Document(page_content=text, metadata={"source": "pasted text"})]
    add_to_store(docs)


# ---------- Asking questions ----------
def retrieve_context(query: str, k: int = 3):
    retrieved_docs = vector_store.similarity_search(query, k=k)

    docs_content = ""
    for doc in retrieved_docs:
        docs_content += f"Source: {doc.metadata}\n"
        docs_content += f"Content: {doc.page_content}\n\n"

    return docs_content, retrieved_docs


def ask_question(user_query):
    context, source_docs = retrieve_context(user_query)

    system_message = f"""You are a helpful chatbot.
Use only the following pieces of context to answer the question.
If the answer is not in the context, say that you don't know.

{context}"""

    messages = [
        {"role": "system", "content": system_message},
        {"role": "user", "content": user_query},
    ]

    response = model.invoke(messages)

    return {
        "answer": response.content,
        "source_documents": source_docs,
        "context_used": context,
    }


# ---------- Simple menu to test everything ----------
while True:
    print("\n1. Add PDF   2. Add URL   3. Add text   4. Ask a question   5. Quit")
    choice = input("Choose: ").strip()

    if choice == "1":
        add_pdf(input("PDF file path: ").strip())
    elif choice == "2":
        add_url(input("URL: ").strip())
    elif choice == "3":
        add_text(input("Paste your text: "))
    elif choice == "4":
        result = ask_question(input("Your question: "))
        print("\nAnswer:", result["answer"])
    elif choice == "5":
        break
