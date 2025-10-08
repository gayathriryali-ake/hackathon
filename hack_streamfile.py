import streamlit as st
from langchain_openai import ChatOpenAI
import httpx
from openai import OpenAI
from PyPDF2 import PdfReader
 
uploaded_file = st.sidebar.file_uploader("Choose a file", type=["pdf", "txt", "csv"])
 
if uploaded_file is not None:
    st.success(f"Uploaded: {uploaded_file.name}")
 
    # Read the PDF
    reader = PdfReader(uploaded_file)
    text = ""
    for page in reader.pages:
        text += page.extract_text() or ""
 
    # Display the extracted text
    st.text_area("PDF Content", text, height=400)
   
st.title("My Chatbot")
query = st.chat_input("Enter your query")
 

