from dotenv import load_dotenv

load_dotenv(override=True)

import os
import tempfile

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel

from langchain_community.document_loaders import PyPDFLoader, WebBaseLoader
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain.chat_models import init_chat_model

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

app = FastAPI()
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# ---------- Your functions from app.py ----------
def add_to_store(docs, name):
    splits = text_splitter.split_documents(docs)
    if not splits:
        raise HTTPException(400, "No readable text found.")
    vector_store.add_documents(documents=splits)
    return {"name": name, "chunks": len(splits)}


def retrieve_context(query: str, k: int = 3):
    retrieved_docs = vector_store.similarity_search(query, k=k)

    docs_content = ""
    for doc in retrieved_docs:
        docs_content += f"Source: {doc.metadata}\n"
        docs_content += f"Content: {doc.page_content}\n\n"

    return docs_content, retrieved_docs


def get_text(response):
    if isinstance(response.content, str):
        return response.content
    return "".join(
        block.get("text", "") for block in response.content if isinstance(block, dict)
    )


# ---------- Request shapes ----------
class UrlIn(BaseModel):
    url: str


class TextIn(BaseModel):
    title: str = "Pasted text"
    text: str


class AskIn(BaseModel):
    question: str


# ---------- Endpoints ----------
@app.post("/add-pdf")
def add_pdf(file: UploadFile = File(...)):
    with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as tmp:
        tmp.write(file.file.read())
        path = tmp.name
    try:
        docs = PyPDFLoader(path).load()
    except Exception as e:
        raise HTTPException(400, f"Could not read that PDF: {e}")
    finally:
        os.remove(path)
    for d in docs:
        d.metadata["source"] = file.filename
    return add_to_store(docs, file.filename)


@app.post("/add-url")
def add_url(body: UrlIn):
    try:
        docs = WebBaseLoader(web_paths=[body.url]).load()
    except Exception as e:
        raise HTTPException(400, f"Could not load that URL: {e}")
    return add_to_store(docs, body.url)


@app.post("/add-text")
def add_text(body: TextIn):
    docs = [Document(page_content=body.text, metadata={"source": body.title})]
    return add_to_store(docs, body.title)


@app.post("/ask")
def ask(body: AskIn):
    context, source_docs = retrieve_context(body.question)

    system_message = f"""You are a helpful chatbot.
Use only the following pieces of context to answer the question.
If the answer is not in the context, say that you don't know.

{context}"""

    messages = [
        {"role": "system", "content": system_message},
        {"role": "user", "content": body.question},
    ]
    response = model.invoke(messages)

    seen, sources = set(), []
    for doc in source_docs:
        key = (doc.metadata.get("source"), doc.metadata.get("page"))
        if key not in seen:
            seen.add(key)
            sources.append({"source": key[0], "page": key[1]})

    return {"answer": get_text(response), "sources": sources}


@app.get("/")
def home():
    return FileResponse(os.path.join(os.path.dirname(os.path.abspath(__file__)), "index.html"))
