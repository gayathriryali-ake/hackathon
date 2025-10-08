from langdetect import detect
from deep_translator import GoogleTranslator
from indic_transliteration import sanscript
from indic_transliteration.sanscript import transliterate
from langchain_community.chat_models import ChatOpenAI
from langchain.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI
from openai import OpenAI
import httpx
 
 
import streamlit as st
 
st.title("Agricultural BOT")
 
# Initialize LLM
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
llm = get_eli_chat_model()
 
 
 
class MultilingualHelper:
    def __init__(self, llm):
        self.llm = llm
        self.translit_languages = {
            "te": sanscript.TELUGU,
            "hi": sanscript.DEVANAGARI,
            "ta": sanscript.TAMIL
        }
 
   
    # Language Detection
    def detect_language(self, text: str) -> str:
        """Detect language code using langdetect"""
        try:
            lang_code = detect(text)
        except:
            lang_code = "en"
        return lang_code
 
 
    # Transliterate if needed
    def transliterate_if_needed(self, text: str, lang: str) -> str:
        """Transliterate Latin letters to native script if needed"""
        if any('a' <= c.lower() <= 'z' for c in text) and lang in self.translit_languages:
            try:
                text = transliterate(text, sanscript.ITRANS, self.translit_languages[lang])
            except:
                pass
        return text
 
 
    # Translate text
    def translate_text(self, text: str, target_lang: str = "en") -> str:
        """Translate text to target language using deep_translator"""
        try:
            return GoogleTranslator(source='auto', target=target_lang).translate(text)
        except Exception as e:
            print("Translation error:", e)
            return text
 
 
    # Call LLM for answer
    def get_llm_answer(self, english_question: str) -> str:
        """Call LLM to get answer in English"""
        prompt = ChatPromptTemplate.from_template(
            """Answer the following question in detail:\n{question}
            give the proper answers based on the question {question} not include extra points
            answer format is bold index and point-wise with detailed explanation don't mention name as point in the output
            give suggestion to user based on the result
            """
        )
        return self.llm.predict(prompt.format(question=english_question))
 
 
 
#Full multilingual QA
def qa_multilingual(user_query: str, helper: MultilingualHelper) -> str:
    # Detect user language
    source_lang = helper.detect_language(user_query)
 
    print(f"Detected language: {source_lang}")
 
    # Transliterate if needed
    if source_lang in helper.translit_languages:
        user_query = helper.transliterate_if_needed(user_query, source_lang)
 
    # Translate question to English
    english_question = helper.translate_text(user_query, target_lang="en") if source_lang != "en" else user_query
 
    # Get LLM answer in English
    english_answer = helper.get_llm_answer(english_question)
 
    # Translate answer back to user's language
    final_answer = helper.translate_text(english_answer, target_lang=source_lang) if source_lang != "en" else english_answer
 
    return final_answer
 
 
# ask the queastion here
user_query = st.chat_input("Ask your question here in any language")
helper = MultilingualHelper(llm)
 
if user_query:  
    st.write("Question: ", user_query)
    with st.spinner("Generating answer..."):
        answer = qa_multilingual(user_query,helper)
    print(answer)
    st.write(answer)
 