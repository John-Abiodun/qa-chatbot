import streamlit as st
from transformers import pipeline

st.set_page_config(page_title="Q&A Chatbot", page_icon="💬")
st.title("Q&A Chatbot")
st.write("Ask a question below, or paste optional notes for the bot to answer from.")

@st.cache_resource
def load_qa_model():
    return pipeline("text2text-generation", model="google/flan-t5-base")

qa_model = load_qa_model()

with st.expander("Optional: Paste context / notes"):
    context = st.text_area("Reference text", height=120, placeholder="Leave blank for general questions...")

if "messages" not in st.session_state:
    st.session_state.messages = []

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

question = st.chat_input("Type your question...")

if question:
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    if context.strip():
        prompt = f"Answer the question based on the context.\n\nContext: {context[:1200]}\n\nQuestion: {question}\n\nAnswer:"
    else:
        prompt = f"Answer the following question clearly and concisely:\n\nQuestion: {question}\n\nAnswer:"

    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            response = qa_model(prompt, max_new_tokens=200, do_sample=False)[0]["generated_text"].strip()
        st.markdown(response)

    st.session_state.messages.append({"role": "assistant", "content": response})
