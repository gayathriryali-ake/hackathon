import streamlit as st
from langchain_openai import ChatOpenAI
import httpx
from openai import OpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_community.document_loaders.recursive_url_loader import RecursiveUrlLoader
import requests
from bs4 import BeautifulSoup as Soup
 
# step1 : fetch the web page Symptom checker
url = "https://symptoms.webmd.com/"
loader = RecursiveUrlLoader(
    url=url, max_depth=2, extractor=lambda x: Soup(x, "html.parser").text
)
docs = loader.load()
 
# Sort the list based on the URLs and get the text
d_sorted = sorted(docs, key=lambda x: x.metadata["source"])
d_reversed = list(reversed(d_sorted))
concatenated_content = "\n\n\n --- \n\n\n".join(
    [doc.page_content for doc in d_reversed]
)

# Initialize OpenAI client
def get_eli_chat_model(temperature: float = 0.0, model_name: str = "qwen2.5-7b"):
    client = OpenAI(
        api_key="eli-1ecbf107-d130-4772-a109-2f00a69cbb1f",
        base_url="https://gateway.eli.gaia.gic.ericsson.se/api/openai/v1",
        http_client=httpx.Client(verify=False),
    )
    llm = ChatOpenAI(
        model=model_name,
        temperature=temperature,
        max_tokens=None,
        timeout=None,
        max_retries=2,
        api_key="xxx",
        base_url="xxx",
    )
    llm.client = client.chat.completions
    return llm
chat = get_eli_chat_model()
 
# Title of the app
st.title("Chatbot for Doctor Consultation and Pharmacist")
 
# Display a message
st.write("Click the Doctor or Pharmacist buttons below to trigger an action:")
 
# Initialize chat history
if "messages" not in st.session_state:
    st.session_state.messages = []
 
# Display previous messages
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.write(msg["content"])
 
# Handle new user input
query = st.chat_input("Please explain your symptoms")
 
if query:
    # Add user message to history
    st.session_state.messages.append({"role": "user", "content": query})
    with st.chat_message("user"):
        st.write(query)
 
    # Get assistant response
    system_template = "You act as a medical doctor. You provide helpful, and safe medical advice based on user symptoms. You may suggest over-the-counter remedies or recommend seeing a healthcare professional when necessary."
    prompt_template = ChatPromptTemplate.from_messages(
        [("system", system_template)]
    )
    prompt = prompt_template.invoke({"text": "{query}"})
    response = chat.invoke(query)  
    st.session_state.messages.append({"role": "Dr assistant", "content": response.content})
    st.session_state.messages.append({"role": "Dr assistant", "content":f"Summarize this webpage:\n{concatenated_content}"})
    
    with st.chat_message("Dr assistant"):
        st.write(response.content)
 
    