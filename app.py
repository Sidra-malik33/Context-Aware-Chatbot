import streamlit as st
import os
import glob

# LangChain imports
from langchain.document_loaders import TextLoader
from langchain.text_splitter import CharacterTextSplitter
from langchain.embeddings import HuggingFaceEmbeddings
from langchain.vectorstores import FAISS
from langchain.memory import ConversationBufferMemory
from langchain.chains import ConversationalRetrievalChain

# Gemini
from langchain_google_genai import ChatGoogleGenerativeAI

# =========================
# 🔐 API KEY
# =========================
os.environ["GOOGLE_API_KEY"] = "AIzaSyC9xPSF_RhglMJ6Ajba"

# =========================
# 📂 LOAD DATA
# =========================
@st.cache_resource
def load_data():
    documents = []
    for file in glob.glob("data/.txt"):
        loader = TextLoader(file, encoding="utf-8")
        documents.extend(loader.load())
    return documents

# =========================
# 🧠 CREATE RAG PIPELINE
# =========================
@st.cache_resource
def setup_rag():
    documents = load_data()

    # Split
    splitter = CharacterTextSplitter(chunk_size=500, chunk_overlap=50)
    docs = splitter.split_documents(documents)

    # Embeddings
    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )

    # Vector DB
    vectorstore = FAISS.from_documents(docs, embeddings)

    # Memory
    memory = ConversationBufferMemory(
        memory_key="chat_history",
        return_messages=True
    )

    # Gemini LLM
    llm = ChatGoogleGenerativeAI(
        model="gemini-2.5-flash",
        temperature=0.3
    )

    # Chain
    qa_chain = ConversationalRetrievalChain.from_llm(
        llm=llm,
        retriever=vectorstore.as_retriever(),
        memory=memory
    )

    return qa_chain

# Initialize chain
qa_chain = setup_rag()

# =========================
# 🎨 UI
# =========================
st.set_page_config(page_title="Context Aware AI Chatbot", layout="wide")

st.title("💬 Context Aware AI Chatbot")
st.caption("RAG + Gemini 2.5 Flash")

# Chat history
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

# Input
query = st.chat_input("Ask your financial question...")

# Process input
if query:
    with st.spinner("Thinking... 🤖"):
        result = qa_chain.invoke({"question": query})
        response = result["answer"]

    st.session_state.chat_history.append(("user", query))
    st.session_state.chat_history.append(("bot", response))

# Display chat
for role, message in st.session_state.chat_history:
    if role == "user":
        st.chat_message("user").write(message)
    else:
        st.chat_message("assistant").write(message)