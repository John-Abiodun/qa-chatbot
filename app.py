import json
import random
from datetime import datetime, timezone

import streamlit as st
from transformers import pipeline

MODEL_ID = "google/flan-t5-base"
MAX_CONTEXT_CHARS = 1800

STARTER_PROMPTS = [
    "Summarize the difference between supervised and unsupervised learning in two sentences.",
    "Give three practical steps to prepare for a technical product demo.",
    "Explain why unit economics matter more than vanity revenue early on.",
    "Draft a concise two-line follow-up after a client discovery call.",
    "What is the difference between precision and recall in classification?",
]

st.set_page_config(
    page_title="Q&A Assistant · Ahuvbethel",
    page_icon="·",
    layout="centered",
)

st.markdown(
    """
    <style>
      @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600&display=swap');

      html, body, [class*="css"] {
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
      }

      .stApp {
        background: #F6F5F1;
        color: #141413;
      }

      .block-container {
        max-width: 720px;
        padding-top: 3rem;
        padding-bottom: 4rem;
      }

      .brand {
        font-size: 0.75rem;
        letter-spacing: 0.14em;
        text-transform: uppercase;
        color: #6B6A65;
        margin-bottom: 0.45rem;
      }

      h1 {
        font-size: 2rem !important;
        font-weight: 600 !important;
        letter-spacing: -0.025em !important;
        margin-bottom: 0.35rem !important;
        color: #141413 !important;
      }

      .lead {
        font-size: 1rem;
        color: #575652;
        margin-bottom: 1.5rem;
        line-height: 1.5;
      }

      .stTextArea textarea {
        background: #FFFFFF !important;
        border: 1px solid #DCDAD2 !important;
        border-radius: 12px !important;
        padding: 0.9rem !important;
        font-size: 0.95rem !important;
        line-height: 1.55 !important;
        color: #141413 !important;
      }

      .stTextArea textarea:focus {
        border-color: #141413 !important;
        box-shadow: none !important;
      }

      .stButton > button[kind="primary"] {
        background: #141413 !important;
        color: #F6F5F1 !important;
        border: none !important;
        border-radius: 10px !important;
        font-weight: 500 !important;
      }

      .footer-note {
        margin-top: 2.25rem;
        font-size: 0.8rem;
        color: #7A7872;
      }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource(show_spinner=False)
def load_qa():
    return pipeline("text2text-generation", model=MODEL_ID)


def _build_deck(exclude: str | None = None) -> list[str]:
    deck = STARTER_PROMPTS.copy()
    random.shuffle(deck)
    if exclude and len(deck) > 1 and deck[-1] == exclude:
        deck[0], deck[-1] = deck[-1], deck[0]
    return deck


def init_state() -> None:
    st.session_state.setdefault("messages", [])
    st.session_state.setdefault("last_starter", None)
    st.session_state.setdefault("queued_prompt", None)
    if "starter_deck" not in st.session_state:
        st.session_state["starter_deck"] = _build_deck()


def draw_starter() -> None:
    deck = st.session_state["starter_deck"]
    last = st.session_state["last_starter"]
    if not deck:
        deck = _build_deck(exclude=last)
    prompt = deck.pop()
    if prompt == last and len(STARTER_PROMPTS) > 1:
        prompt = random.choice([p for p in STARTER_PROMPTS if p != last])
    st.session_state["starter_deck"] = deck
    st.session_state["last_starter"] = prompt
    st.session_state["queued_prompt"] = prompt


init_state()

st.markdown('<div class="brand">Ahuvbethel</div>', unsafe_allow_html=True)
st.title("Q&A Assistant")
st.markdown(
    '<p class="lead">Ask a direct question, or attach reference notes to keep answers grounded in your text.</p>',
    unsafe_allow_html=True,
)

with st.expander("Optional reference notes"):
    context = st.text_area(
        "Notes",
        height=120,
        max_chars=MAX_CONTEXT_CHARS,
        label_visibility="collapsed",
        placeholder="Paste notes, a paragraph, or study material to answer from…",
    )

c_starter, c_clear, c_export = st.columns([1.25, 0.9, 1.35])
c_starter.button("Try prompt", use_container_width=True, on_click=draw_starter)
if c_clear.button("Clear chat", use_container_width=True):
    st.session_state["messages"] = []
    st.rerun()
if st.session_state["messages"]:
    transcript = {
        "exported_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "model": MODEL_ID,
        "messages": st.session_state["messages"],
    }
    c_export.download_button(
        "Export JSON",
        data=json.dumps(transcript, indent=2),
        file_name="qa-assistant-chat.json",
        mime="application/json",
        use_container_width=True,
    )

for msg in st.session_state["messages"]:
    with st.chat_message(msg["role"]):
        st.write(msg["content"])

typed_prompt = st.chat_input("Ask a question…")
active_prompt = typed_prompt or st.session_state.pop("queued_prompt", None)

if active_prompt:
    prompt = active_prompt.strip()
    if prompt:
        st.session_state["messages"].append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.write(prompt)

        with st.chat_message("assistant"):
            try:
                qa = load_qa()
                if context.strip():
                    full_prompt = (
                        "Answer the question using only the notes below.\n"
                        f"Notes: {context.strip()}\n"
                        f"Question: {prompt}"
                    )
                else:
                    full_prompt = f"Answer clearly and concisely: {prompt}"

                with st.spinner("Thinking…"):
                    answer = qa(full_prompt, max_new_tokens=200, do_sample=False)[0][
                        "generated_text"
                    ].strip()

                output = answer or "I could not generate an answer for that input."
                st.write(output)
                st.session_state["messages"].append({"role": "assistant", "content": output})
            except Exception:
                st.error("Unable to answer right now. Please try again.")

st.markdown(
    f'<p class="footer-note">Model: {MODEL_ID}. Always verify important answers independently.</p>',
    unsafe_allow_html=True,
)
