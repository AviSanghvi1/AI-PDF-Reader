import os
from dotenv import load_dotenv
import streamlit as st

from langchain_community.document_loaders import PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_google_genai import (
    GoogleGenerativeAIEmbeddings,
    ChatGoogleGenerativeAI,
)
from langchain.vectorstores import FAISS
from langchain.chains.question_answering import load_qa_chain

load_dotenv()

api_key = os.getenv("GOOGLE_API_KEY")

st.title("📄 AI PDF Reader (Gemini)")

pdf = st.file_uploader("Upload PDF", type="pdf")

if pdf:

    with open("temp.pdf", "wb") as f:
        f.write(pdf.read())

    loader = PyPDFLoader("temp.pdf")
    docs = loader.load()

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200
    )

    documents = splitter.split_documents(docs)

    embeddings = GoogleGenerativeAIEmbeddings(
        model="models/embedding-001",
        google_api_key=api_key
    )

    db = FAISS.from_documents(documents, embeddings)

    llm = ChatGoogleGenerativeAI(
        model="gemini-2.5-flash",
        google_api_key=api_key
    )

    chain = load_qa_chain(llm, chain_type="stuff")

    question = st.text_input("Ask a question")

    if question:
        docs = db.similarity_search(question)

        answer = chain.run(
            input_documents=docs,
            question=question
        )

        st.write("### Answer")
        st.write(answer)
