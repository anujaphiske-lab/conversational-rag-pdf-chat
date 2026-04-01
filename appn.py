import streamlit as st
import os
from langchain_groq import ChatGroq
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain.chains import create_history_aware_retriever, create_retrieval_chain
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.runnables.history import RunnableWithMessageHistory
from langchain_community.chat_message_histories import ChatMessageHistory

# 1. Setup Embeddings (Global)
embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

st.title("Conversational RAG with PDF upload")

api_key = st.sidebar.text_input("Groq API Key", type="password")
session_id = st.sidebar.text_input("Session ID", value="default_session")

# 2. Initialize Session State for Store and Vector Database
if 'store' not in st.session_state:
    st.session_state.store = {}

if api_key:
    llm = ChatGroq(groq_api_key=api_key, model_name="llama-3.1-8b-instant")

    uploaded_files = st.file_uploader("Upload PDFs", type='pdf', accept_multiple_files=True)

    # 3. CRITICAL: Process PDFs ONLY ONCE
    if uploaded_files and "vectorstore" not in st.session_state:
        with st.spinner("Processing documents..."):
            documents = []
            for uploaded_file in uploaded_files:
                temp_path = f"./temp_{uploaded_file.name}"
                with open(temp_path, "wb") as f:
                    f.write(uploaded_file.getbuffer())
                
                loader = PyPDFLoader(temp_path)
                documents.extend(loader.load())
                os.remove(temp_path)

            text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
            splits = text_splitter.split_documents(documents)
            
            # Save to session state so it persists across reruns
            st.session_state.vectorstore = Chroma.from_documents(
                documents=splits, 
                embedding=embeddings
            )
            st.success("Vector Store Created!")

    # 4. Define the Chain (Only if vectorstore exists)
    if "vectorstore" in st.session_state:
        retriever = st.session_state.vectorstore.as_retriever()

        # Contextualize Question Prompt
        context_q_system_prompt = (
            "Given a chat history and the latest user question, "
            "reformulate it into a standalone question."
        )
        context_q_prompt = ChatPromptTemplate.from_messages([
            ("system", context_q_system_prompt),
            MessagesPlaceholder("chat_history"),
            ("human", "{input}"),
        ])

        history_aware_retriever = create_history_aware_retriever(llm, retriever, context_q_prompt)

        # QA Prompt
        system_prompt = (
            "Use the context to answer the question. Mention you do not know the answer if the context does not contain the information. Be concise and accurate."
            "but you may also rely on the chat history if the information is not explicitly in the context. "
            "Context: {context}"
        )
        qa_prompt = ChatPromptTemplate.from_messages([
            ("system", system_prompt),
            MessagesPlaceholder("chat_history"),
            ("human", "{input}"),
        ])

        question_answer_chain = create_stuff_documents_chain(llm, qa_prompt)
        rag_chain = create_retrieval_chain(history_aware_retriever, question_answer_chain)

        def get_session_history(sess_id: str):
            if sess_id not in st.session_state.store:
                st.session_state.store[sess_id] = ChatMessageHistory()
            return st.session_state.store[sess_id]

        # 5. The Final Stateful Chain
        conversational_rag_chain = RunnableWithMessageHistory(
            rag_chain,
            get_session_history,
            input_messages_key="input",
            history_messages_key="chat_history", # Matches the Placeholder
            output_message_key="answer",
        )

        # 6. Chat Interface

        # This loop ensures that all previous messages are re-rendered on the screen 
        # every time the user sends a new message.
        if session_id in st.session_state.store:
            for message in st.session_state.store[session_id].messages:
                # Check if the message is from the Human or the AI
                role = "user" if message.type == "human" else "assistant"
                with st.chat_message(role):
                    st.markdown(message.content)

        # Capture new user input
        user_input = st.chat_input("Ask a question about your PDF:")

        if user_input:
            # 1. Display the user's current message immediately
            with st.chat_message("user"):
                st.markdown(user_input)

            # 2. Generate the response
            with st.spinner("Thinking..."):
                response = conversational_rag_chain.invoke(
                    {"input": user_input},
                    config={"configurable": {"session_id": session_id}}
                )
                answer = response['answer']

            # 3. Display the assistant's response
            with st.chat_message("assistant"):
                st.markdown(answer)