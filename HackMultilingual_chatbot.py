import streamlit as st
from langdetect import detect
from transformers import AutoTokenizer, AutoModelForCausalLM, pipeline
import httpx
from openai import OpenAI
from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage

def get_eli_chat_model(temperature: float = 0.0, model_name: str = "qwen2.5-7b"):
    # Create an instance of the OpenAI client
    client = OpenAI(
        api_key="xxx",
        base_url="xxx",
        http_client=httpx.Client(verify=False),
    )
    # Create an instance of ChatOpenAI
    llm = ChatOpenAI(
        model=model_name,
        temperature=temperature,
        max_tokens=None,
        timeout=None,
        max_retries=2,
        api_key="eli-18edf06d-cab1-414c-b7f0-623c60eb291b",
        base_url="https://gateway.eli.gaia.gic.ericsson.se/api/openai/v1",
    )
    # Now we plug the OpenAI client into our langchain-openai interface
    llm.client = client.chat.completions
    return llm
 
chat_pipeline = get_eli_chat_model()

# Streamlit UI setup
st.set_page_config(page_title="Multilingual Chatbot", layout="centered")
st.title("🌐 Multilingual Chatbot")

# Initialize chat history
if "history" not in st.session_state:
    st.session_state.history = []

# User input
user_input = st.text_input("You:", key="input")

if user_input:
    # Detect language
    try:
        user_lang = detect(user_input)
    except:
        user_lang = "en"  # fallback

    # Construct prompt
    prompt = f"Respond in the same language ({user_lang}) to the following message:\n{user_input}"

    # Generate response
    

    messages = [HumanMessage(content=prompt)]
    response = chat_pipeline(messages)
    reply = response.content.strip()


    # Save and display chat
    st.session_state.history.append(("You", user_input))
    st.session_state.history.append(("Bot", reply))

# Display chat history
for speaker, text in st.session_state.history:
    st.markdown(f"**{speaker}:** {text}")