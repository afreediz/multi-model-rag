
# 📚 Multi-Model RAG System

## 🚀 Introduction
This project is a **multi-model Retrieval-Augmented Generation (RAG) system** designed to extract and query information from PDFs efficiently.  
It can handle **text, images, and vector graphics**, and uses an **Agent-based RAG system** to answer user queries intelligently.

---

## 📂 Project Structure
```
project/
│── extractor.py      # Extracts text, images, and vectors from PDFs
│── rag.py            # Vectorizes data and stores it in a vector database
│── agent.py          # Simple agent using LlamaIndex & Ollama
│── agent_azure.py    # Agent built with LangChain & Azure OpenAI
│── main.py           # API server (FastAPI)
│── views.py          # Pydantic models for request/response handling
```

---

## Quick run:
```
source venv/bin/activate
python project/main.py
```

## 🔄 Workflow

### 1️⃣ Extraction
- Uses **PyMuPDF (fitz)** to extract **text & images**.  
- For **vector graphics**, applies algorithms to detect meaningful structures (avoiding trivial ones like bullet points or underlines).  
- Useful vectors are cropped and saved as images.  
- All extracted contents are stored in the **output directory**.

### 2️⃣ Embedding
- **Text** → embedded with [`BAAI/bge-base-en-v1.5`](https://huggingface.co/BAAI/bge-base-en-v1.5)  
- **Images & vectors** → embedded with [`CLIP ViT-B/32`](https://huggingface.co/openai/clip-vit-base-patch32)  
- Stored in **ChromaDB** as separate collections for efficient retrieval.

### 3️⃣ Retrieval & Generation
- A user query is passed to an **Agent**.  
- The agent decides which action to perform and constructs a retrieval query.  
- Relevant **text documents** and **image documents** (converted to descriptive text via LLM) are fetched.  
- Based on the combined context, the system generates a final response.

### 4️⃣ API & UI
- A **FastAPI backend** serves the RAG pipeline.  
- Includes **WebSocket** support for real-time chat.  
- A simple **chatbot UI** (HTML, CSS, JS) allows users to:
  - Upload PDFs 📄
  - Ask queries 💬
  - Get interactive responses ⚡

---

## ⚙️ Notes & Performance
- Default model: **`llama3`** (runs locally on CPU → slow & less efficient).  
- Vision models like **`llama3.2-vision`** are supported but resource-heavy.  
- An example Azure-powered agent (`agent_azure.py`) is provided — configure with `.env.example` at the root.  
- For open-source alternatives, use the agent in `project/agent.py`.

---

## ✨ Features Recap
✅ Multi-modal extraction (text, images, vectors)  
✅ Efficient embeddings with BGE + CLIP  
✅ Agent-based RAG with LlamaIndex / LangChain  
✅ Real-time chatbot API & UI  
✅ Support for local & cloud LLMs  

---

## 🛠️ Tech Stack
- **Backend:** FastAPI, WebSockets  
- **Agents:** LlamaIndex, LangChain  
- **Embeddings:** BGE, CLIP  
- **Vector DB:** ChromaDB  
- **Frontend:** HTML, CSS, JS  
- **PDF Processing:** PyMuPDF (fitz)

---

## 📌 Future Improvements
- Optimize for GPU acceleration ⚡  
- Add support for multilingual OCR (English + Malayalam) ✍️  
- Enhance UI with better visualization of retrieved content 🖼️  
- Experiment with advanced open-source LLMs 🚀  

---

💡 *This project demonstrates how RAG can be extended to multi-modal documents, paving the way for more intelligent and versatile document understanding systems.*
