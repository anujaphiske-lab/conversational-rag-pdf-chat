# 🤖 Conversational RAG with PDF Upload & Chat History

This project is a **Conversational RAG (Retrieval-Augmented Generation)** application that allows users to upload multiple PDF documents and ask questions about their content. The system maintains a stateful conversation history, meaning it can understand follow-up questions and maintain context throughout the chat session.

## 🚀 Features
* **Multi-PDF Upload:** Process and index multiple documents simultaneously.
* **Stateful Conversation:** Remembers previous interactions to answer context-dependent questions.
* **History-Aware Retrieval:** Reformulates user queries based on chat history to improve search accuracy.
* **Fast Inference:** Powered by **Groq** (Llama 3.1 8B) for near-instant responses.
* **Local Embeddings:** Uses `sentence-transformers/all-MiniLM-L6-v2` via HuggingFace for efficient text vectorization.
* **Streamlit UI:** A clean, ChatGPT-like interface for seamless interaction.

## 🛠️ Tech Stack
* **Framework:** [LangChain](https://www.langchain.com/)
* **LLM:** Groq (Llama-3.1-8b-instant)
* **Vector Database:** [ChromaDB](https://www.trychroma.com/)
* **Embeddings:** HuggingFace Transformers
* **Frontend:** [Streamlit](https://streamlit.io/)
