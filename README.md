# 🤖 RAG Assistant

A **Retrieval-Augmented Generation (RAG)** application that enables users to ask questions over their own documents using Large Language Models (LLMs). The application combines semantic search with AI-generated responses to provide accurate, context-aware answers.

## ✨ Features

- 📄 Upload and query custom documents
- 🔍 Semantic search using vector embeddings
- 🧠 Context-aware responses powered by Mistral AI
- 🗂️ ChromaDB vector database for efficient retrieval
- 💬 Interactive Streamlit web interface
- ⚡ Fast document indexing and retrieval

---

## 🛠️ Tech Stack

| Category | Technologies |
|----------|--------------|
| Language | Python |
| LLM | Mistral AI |
| Framework | LangChain |
| Vector Database | ChromaDB |
| Embeddings | HuggingFace Embeddings |
| Frontend | Streamlit |
| Environment | python-dotenv |

---

## 🏗️ Architecture

```
                 User Query
                      │
                      ▼
             Streamlit Interface
                      │
                      ▼
              LangChain Pipeline
                      │
        ┌─────────────┴─────────────┐
        │                           │
        ▼                           ▼
  ChromaDB Vector Store       Mistral AI
        │                           ▲
        ▼                           │
 Relevant Document Chunks ──────────┘
                │
                ▼
         Final AI Response
```

---

## 📂 Project Structure

```
rag_app/
│
├── app.py                 # Streamlit application
├── requirements.txt       # Dependencies
├── .env                   # API Keys
├── data/                  # Documents
├── chroma_db/             # Vector database
├── utils/
│   ├── loader.py
│   ├── embeddings.py
│   └── retriever.py
└── README.md
```

---

## ⚙️ Installation

### Clone the repository

```bash
git clone https://github.com/Harshithkt/rag_app.git

cd rag_app
```

### Create a virtual environment

```bash
python -m venv .venv
```

Activate it

**Windows**

```bash
.venv\Scripts\activate
```

**macOS/Linux**

```bash
source .venv/bin/activate
```

### Install dependencies

```bash
pip install -r requirements.txt
```

---

## 🔑 Environment Variables

Create a `.env` file in the project root.

```env
MISTRAL_API_KEY=your_api_key_here
```

---

## ▶️ Run the Application

```bash
streamlit run app.py
```

---

## 🚀 How It Works

1. Upload documents.
2. Documents are split into smaller chunks.
3. Text embeddings are generated.
4. Embeddings are stored in ChromaDB.
5. User submits a question.
6. Relevant chunks are retrieved.
7. Mistral AI generates an answer using the retrieved context.
8. The final response is displayed in the Streamlit interface.

---

## 📸 Demo

Add screenshots or a demo GIF here.

```
docs/
├── home.png
├── upload.png
└── answer.png
```

---

## 📈 Future Improvements

- Support for PDF, DOCX, TXT, and HTML
- Conversation memory
- Multi-document retrieval
- Source citation highlighting
- Authentication
- Docker deployment
- Cloud deployment

---

## 🤝 Contributing

Contributions are welcome.

1. Fork the repository
2. Create a feature branch

```bash
git checkout -b feature-name
```

3. Commit your changes

```bash
git commit -m "Add new feature"
```

4. Push your branch

```bash
git push origin feature-name
```

5. Open a Pull Request

---

## 👨‍💻 Author

**Harshith K T**

- GitHub: https://github.com/Harshithkt
- LinkedIn: https://linkedin.com/in/harshith-kt

---

## ⭐ Show Your Support

If you found this project helpful, consider giving it a ⭐ on GitHub!
