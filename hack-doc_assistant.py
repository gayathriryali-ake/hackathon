import streamlit as st
from PyPDF2 import PdfReader #library to read pdf files
from langchain.text_splitter import RecursiveCharacterTextSplitter#library to split pdf files
import os
from langchain.vectorstores import FAISS #for vector embeddings
from langchain.chains.question_answering import load_qa_chain #to chain the prompts
from langchain.prompts import PromptTemplate #to create prompt templates
from langchain import hub
from langchain_chroma import Chroma
from langchain_community.embeddings import HuggingFaceBgeEmbeddings
from langchain_openai import ChatOpenAI
import httpx
from openai import OpenAI
 
embeddings = HuggingFaceBgeEmbeddings(
            model_name="BAAI/bge-base-en-v1.5",
            model_kwargs={"device": "cpu", "trust_remote_code": True},
            encode_kwargs={"normalize_embeddings": True},)  
 
def get_eli_chat_model(temperature: float = 0.0, model_name: str = "qwen2.5-7b"):
    # Create an instance of the OpenAI client
    client = OpenAI(
        api_key="eli-0689a252-9b74-45bc-89fd-f607f9bf85c6",
        base_url="https://gateway.eli.gaia.gic.ericsson.se/api/openai/v1",
        http_client=httpx.Client(verify=False),
    )
    # Create an instance of ChatOpenAIs
    llm = ChatOpenAI(
        model=model_name,
        temperature=temperature,
        max_tokens=None,
        timeout=None,
        max_retries=2,
        api_key="xxx",
        base_url="xxx",
    )
    # Now we plug the OpenAI client into our langchain-openai interface
    llm.client = client.chat.completions
    return llm
 
def get_pdf_text(pdf_docs):
    text = ""
    # iterate over all pdf files uploaded
    for pdf in pdf_docs:
        pdf_reader = PdfReader(pdf)
        # iterate over all pages in a pdf
        for page in pdf_reader.pages:
            text += page.extract_text()
    return text
 
def get_text_chunks(text):
    # create an object of RecursiveCharacterTextSplitter with specific chunk size and overlap size
    text_splitter = RecursiveCharacterTextSplitter(chunk_size = 10000, chunk_overlap = 1000)
    # now split the text we have using object created
    chunks = text_splitter.split_text(text)
 
    return chunks
 
def get_vector_store(text_chunks):
    # Create an embedding instance.  
    vector_store = FAISS.from_texts(text_chunks,embeddings) # use the embedding object on the splitted text of pdf docs
    vector_store.save_local("faiss_index") # save the embeddings in local
 
def get_conversation_chain():
 
    model = get_eli_chat_model()
    # define the prompt
    prompt_template = """
    Answer the question as detailed as possible from the provided context, make sure to provide all the details, if the answer is not in
    provided context just say, "answer is not available in the context", don't provide the wrong answer\n\n
    Context:\n {context}?\n
    Question: \n{question}\n
 
    Answer:
    """
 
   
    prompt = PromptTemplate(template = prompt_template, input_variables= ["context","question"])
    print("Prompt: ", prompt)
    chain = load_qa_chain(model,chain_type="stuff",prompt = prompt)
 
    return chain
 
def user_input(user_question):
    # user_question is the input question
    # load the local faiss db
    new_db = FAISS.load_local("faiss_index", embeddings, allow_dangerous_deserialization=True)
 
    # using similarity search, get the answer based on the input
    docs = new_db.similarity_search(user_question)
    print("Documents Returned: ", docs)
    chain = get_conversation_chain()
 
   
    response = chain(
        {"input_documents":docs, "question": user_question}
        , return_only_outputs=True)
 
   
    return response["output_text"]
   
 
def main():
    st.set_page_config("Chat PDF")
    st.header("Chat with PDF using LLM")
    with st.sidebar:
        st.title("Menu:")
        pdf_docs = st.file_uploader("Upload your PDF Files and Click on the Submit & Process Button", accept_multiple_files=True)
        if st.button("Submit & Process"):
            with st.spinner("Processing..."):
                raw_text = get_pdf_text(pdf_docs)
                text_chunks = get_text_chunks(raw_text)
                get_vector_store(text_chunks)
                st.success("Done")
 
    query = st.chat_input("Ask a Question")
    if query:
        with st.chat_message("user"):
            st.write(query)
        with st.spinner("Generating response..."):
            response = user_input(query)
            with st.chat_message("assistant"):
                st.write(response)
 
if __name__ == "__main__":
    main()
 