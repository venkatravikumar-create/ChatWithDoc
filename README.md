DocuChat

DocuChat is a Retrieval-Augmented Generation (RAG) application that enables natural language Q&A across multiple data sources. Simply provide raw text, a web URL, or a PDF document, and DocuChat processes the content to deliver accurate, context-grounded answers.

Features

• Multi-Source Ingestion: Extract and process content from plain text, live web URLs, and PDF files.
• Smart Text Chunking: Splits large documents into manageable, overlapping chunks to preserve semantic context.
• Semantic Vector Search: Converts text chunks into vector embeddings for fast and relevant similarity retrieval.
• Context-Aware Q&A: Generates accurate responses grounded strictly in your provided sources, reducing hallucinations.

How It Works

1. Ingestion: Extracts raw text from your chosen input (PDF upload, pasted text, or scraped web URL).
2. Chunking & Embedding: Breaks the extracted text into smaller chunks and generates vector embeddings.
3. Vector Storage: Stores the embeddings in a vector database for efficient similarity search.
4. Retrieval & Generation: Matches your question against the stored vectors to retrieve the most relevant context, then passes that context to an LLM to generate a clear answer.

Tech Stack

• Language: Python
• Orchestration: LangChain (update if using custom pipelines)
• Vector Store: FAISS / ChromaDB (update with your vector DB)
• LLM & Embeddings: Gemini / Groq / HuggingFace (update with your models)
• Frontend / UI: Streamlit / Gradio (update with your UI framework)

Getting Started


Prerequisites

• Python 3.9+
• An API key for your chosen LLM provider

Installation

1. Clone the repositorybash
git clone https://github.com
cd docuchat
Use code with caution.
2. Create and activate a virtual environmentbash
python -m venv venv
# On Windows:
venv\Scripts\activate
# On macOS/Linux:
source venv/bin/activate
Use code with caution.
3. Install dependenciesbash
pip install -r requirements.txt
Use code with caution.
4. Set up environment variables
Create a .env file in the root directory and add your API key:env
API_KEY=your_api_key_here
Use code with caution.

Usage

Run the application locally:
bash
python app.py
Use code with caution.
(Note: If using Streamlit, run streamlit run app.py instead.)
1. Select your input type (Text, Web URL, or PDF).
2. Submit or upload your content and wait for indexing to complete.
3. Ask questions in the chat interface to get answers based on your documents.

Project Structure

Show Code
Download diagram SVG

Contributing

Contributions, issues, and feature requests are welcome. Feel free to open an issue or submit a pull request.

License

This project is licensed under the MIT License.
