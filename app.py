import io
import json
import random
import re
import time
import uuid
from datetime import datetime, timezone

import streamlit as st
from transformers import pipeline

try:
    from pypdf import PdfReader
except ImportError:
    PdfReader = None

try:
    from docx import Document as DocxDocument
except ImportError:
    DocxDocument = None

MODEL_ID = "google/flan-t5-base"
CHUNK_WORDS = 160
CHUNK_OVERLAP = 30
TOP_K_CHUNKS = 3
MAX_PASTED_CHARS = 12000

STARTER_PROMPTS = [
    "Summarize the key takeaways from my uploaded notes in three bullet points.",
    "Compare supervised and unsupervised learning in plain language.",
    "What are the most important risks or assumptions mentioned in the document?",
    "Turn the main argument of the reference text into a concise executive brief.",
    "Give three practical steps to prepare for a technical product demo.",
]

st.set_page_config(
    page_title="Q&A Assistant · Ahuvbethel",
    page_icon="·",
    layout="wide",
    initial_sidebar_state="expanded",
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

      [data-testid="stSidebar"] {
        background: #EFECE5;
        border-right: 1px solid #DFDCD2;
      }

      .block-container {
        max-width: 820px;
        padding-top: 2.2rem;
        padding-bottom: 4rem;
      }

      .brand {
        font-size: 0.72rem;
        letter-spacing: 0.14em;
        text-transform: uppercase;
        color: #6B6A65;
        margin-bottom: 0.35rem;
      }

      h1 {
        font-size: 1.85rem !important;
        font-weight: 600 !important;
        letter-spacing: -0.025em !important;
        margin-bottom: 0.25rem !important;
        color: #141413 !important;
      }

      .lead {
        font-size: 0.96rem;
        color: #575652;
        margin-bottom: 1.25rem;
      }

      .source-pill {
        display: inline-block;
        padding: 0.18rem 0.6rem;
        margin: 0.15rem 0.25rem 0.15rem 0;
        border-radius: 999px;
        background: #FFFFFF;
        border: 1px solid #DCDAD2;
        font-size: 0.75rem;
        color: #3F3E3A;
      }

      .stButton > button[kind="primary"] {
        background: #141413 !important;
        color: #F6F5F1 !important;
        border: none !important;
        border-radius: 10px !important;
        font-weight: 500 !important;
      }

      .empty-state {
        background: #FFFFFF;
        border: 1px solid #E2DFD7;
        border-radius: 14px;
        padding: 1.6rem 1.8rem;
        margin: 1.2rem 0 1.5rem 0;
      }

      .empty-title {
        font-size: 1.05rem;
        font-weight: 600;
        margin: 0 0 0.35rem 0;
        color: #141413;
      }

      .empty-copy {
        font-size: 0.92rem;
        color: #5F5E59;
        margin: 0;
      }

      .footer-note {
        margin-top: 1.5rem;
        font-size: 0.78rem;
        color: #7A7872;
      }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource(show_spinner=False)
def load_qa_model():
    return pipeline("text2text-generation", model=MODEL_ID)


def _new_conversation(title: str = "New chat") -> dict:
    return {
        "id": str(uuid.uuid4())[:8],
        "title": title,
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "messages": [],
    }


def _build_deck(exclude: str | None = None) -> list[str]:
    deck = STARTER_PROMPTS.copy()
    random.shuffle(deck)
    if exclude and len(deck) > 1 and deck[-1] == exclude:
        deck[0], deck[-1] = deck[-1], deck[0]
    return deck


def init_state() -> None:
    if "conversations" not in st.session_state:
        first = _new_conversation()
        st.session_state["conversations"] = [first]
        st.session_state["active_chat_id"] = first["id"]
    st.session_state.setdefault("documents", {})  # filename -> text
    st.session_state.setdefault("pasted_notes", "")
    st.session_state.setdefault("last_starter", None)
    st.session_state.setdefault("queued_prompt", None)
    st.session_state.setdefault("grounding_mode", "Grounded + general")
    st.session_state.setdefault("max_tokens", 240)
    if "starter_deck" not in st.session_state:
        st.session_state["starter_deck"] = _build_deck()


def get_active_chat() -> dict:
    active_id = st.session_state["active_chat_id"]
    for chat in st.session_state["conversations"]:
        if chat["id"] == active_id:
            return chat
    first = st.session_state["conversations"][0]
    st.session_state["active_chat_id"] = first["id"]
    return first


def create_chat() -> None:
    chat = _new_conversation()
    st.session_state["conversations"].insert(0, chat)
    st.session_state["active_chat_id"] = chat["id"]


def delete_chat(chat_id: str) -> None:
    chats = [c for c in st.session_state["conversations"] if c["id"] != chat_id]
    if not chats:
        chats = [_new_conversation()]
    st.session_state["conversations"] = chats
    if st.session_state["active_chat_id"] == chat_id:
        st.session_state["active_chat_id"] = chats[0]["id"]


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


def extract_file_text(uploaded_file) -> tuple[str, str | None]:
    name = uploaded_file.name
    lower = name.lower()
    raw = uploaded_file.getvalue()

    try:
        if lower.endswith((".txt", ".md", ".csv")):
            return raw.decode("utf-8", errors="replace").strip(), None
        if lower.endswith(".pdf"):
            if PdfReader is None:
                return "", "PDF support requires `pypdf` in requirements.txt."
            reader = PdfReader(io.BytesIO(raw))
            pages = [page.extract_text() or "" for page in reader.pages]
            return "\n\n".join(p.strip() for p in pages if p.strip()), None
        if lower.endswith(".docx"):
            if DocxDocument is None:
                return "", "DOCX support requires `python-docx` in requirements.txt."
            doc = DocxDocument(io.BytesIO(raw))
            paras = [p.text.strip() for p in doc.paragraphs if p.text.strip()]
            return "\n\n".join(paras), None
        return "", f"Unsupported file type: {name}"
    except Exception:
        return "", f"Could not read {name}."


def tokenize(text: str) -> set[str]:
    words = re.findall(r"[a-zA-Z0-9]{2,}", text.lower())
    stop = {"the", "and", "for", "that", "with", "this", "from", "are", "was", "were", "have", "what"}
    return {w for w in words if w not in stop}


def build_chunks(sources: dict[str, str]) -> list[dict]:
    chunks = []
    for source_name, text in sources.items():
        words = text.split()
        if not words:
            continue
        step = max(CHUNK_WORDS - CHUNK_OVERLAP, 1)
        for start in range(0, len(words), step):
            segment = " ".join(words[start : start + CHUNK_WORDS]).strip()
            if segment:
                chunks.append({"source": source_name, "text": segment})
    return chunks


def retrieve_context(query: str, sources: dict[str, str]) -> list[dict]:
    chunks = build_chunks(sources)
    if not chunks:
        return []
    q_tokens = tokenize(query)
    if not q_tokens:
        return chunks[:TOP_K_CHUNKS]

    scored = []
    for chunk in chunks:
        c_tokens = tokenize(chunk["text"])
        overlap = len(q_tokens & c_tokens)
        score = overlap / max(len(q_tokens), 1)
        scored.append((score, chunk))

    scored.sort(key=lambda item: item[0], reverse=True)
    return [item[1] for item in scored[:TOP_K_CHUNKS]]


def format_history(messages: list[dict], limit: int = 4) -> str:
    recent = messages[-limit:]
    lines = []
    for m in recent:
        role = "User" if m["role"] == "user" else "Assistant"
        lines.append(f"{role}: {m['content']}")
    return "\n".join(lines)


def generate_answer(prompt: str, chat_messages: list[dict]) -> tuple[str, list[dict]]:
    sources = dict(st.session_state["documents"])
    notes = st.session_state["pasted_notes"].strip()
    if notes:
        sources["Pasted Notes"] = notes

    matched_chunks = retrieve_context(prompt, sources)
    history_text = format_history(chat_messages[:-1])
    mode = st.session_state["grounding_mode"]
    max_tokens = int(st.session_state["max_tokens"])

    parts = []
    if matched_chunks:
        joined = "\n---\n".join(
            f"[{c['source']}] {c['text']}" for c in matched_chunks
        )
        if mode == "Strict from files":
            parts.append(
                "Answer the question strictly using the reference excerpts below. "
                "If the answer is not present, say you could not find it in the provided files."
            )
        else:
            parts.append(
                "Answer the question clearly and concisely, prioritizing the reference excerpts below."
            )
        parts.append(f"Reference excerpts:\n{joined}")
    else:
        parts.append("Answer the question clearly, accurately, and concisely.")

    if history_text:
        parts.append(f"Recent conversation:\n{history_text}")

    parts.append(f"Question: {prompt}")
    full_prompt = "\n\n".join(parts)

    qa = load_qa_model()
    raw = qa(full_prompt, max_new_tokens=max_tokens, do_sample=False)[0][
        "generated_text"
    ].strip()
    answer = raw or "I could not generate an answer for that input."
    return answer, matched_chunks


def stream_text(text: str):
    for word in text.split(" "):
        yield word + " "
        time.sleep(0.018)


def export_markdown(chat: dict) -> str:
    lines = [f"# {chat['title']}", ""]
    for msg in chat["messages"]:
        role = "You" if msg["role"] == "user" else "Assistant"
        lines.append(f"### {role}")
        lines.append(msg["content"])
        lines.append("")
    return "\n".join(lines)


init_state()
active_chat = get_active_chat()

with st.sidebar:
    st.markdown('<div class="brand">Ahuvbethel Studio</div>', unsafe_allow_html=True)
    if st.button("+ New chat", type="primary", use_container_width=True):
        create_chat()
        st.rerun()

    st.markdown("#### Conversations")
    for chat in st.session_state["conversations"]:
        col_title, col_del = st.columns([5, 1])
        is_active = chat["id"] == active_chat["id"]
        label = f"● {chat['title']}" if is_active else chat["title"]
        if col_title.button(label, key=f"open_{chat['id']}", use_container_width=True):
            st.session_state["active_chat_id"] = chat["id"]
            st.rerun()
        if col_del.button("×", key=f"del_{chat['id']}", help="Delete chat"):
            delete_chat(chat["id"])
            st.rerun()

    st.divider()
    st.markdown("#### Reference Library")
    uploaded_files = st.file_uploader(
        "Upload PDF, DOCX, TXT, MD, or CSV",
        type=["pdf", "docx", "txt", "md", "csv"],
        accept_multiple_files=True,
    )
    if uploaded_files:
        for f in uploaded_files:
            if f.name not in st.session_state["documents"]:
                text, err = extract_file_text(f)
                if err:
                    st.warning(err)
                elif text:
                    st.session_state["documents"][f.name] = text
                else:
                    st.warning(f"No readable text found in {f.name}.")

    if st.session_state["documents"]:
        for fname in list(st.session_state["documents"].keys()):
            c_name, c_rm = st.columns([5, 1])
            c_name.caption(fname)
            if c_rm.button("×", key=f"rm_{fname}", help=f"Remove {fname}"):
                del st.session_state["documents"][fname]
                st.rerun()

    st.text_area(
        "Pasted notes",
        key="pasted_notes",
        height=100,
        max_chars=MAX_PASTED_CHARS,
        placeholder="Paste extra context or study notes…",
    )

    st.divider()
    st.markdown("#### Settings")
    st.radio(
        "Answering mode",
        ["Grounded + general", "Strict from files"],
        key="grounding_mode",
    )
    st.slider("Max response tokens", 80, 380, key="max_tokens", step=20)

    if active_chat["messages"]:
        st.divider()
        st.download_button(
            "Export JSON",
            data=json.dumps(active_chat, indent=2),
            file_name=f"{active_chat['id']}-chat.json",
            mime="application/json",
            use_container_width=True,
        )
        st.download_button(
            "Export Markdown",
            data=export_markdown(active_chat),
            file_name=f"{active_chat['id']}-chat.md",
            mime="text/markdown",
            use_container_width=True,
        )

st.markdown('<div class="brand">Ahuvbethel</div>', unsafe_allow_html=True)
st.title("Q&A Assistant")
st.markdown(
    '<p class="lead">Multi-turn chat with uploaded documents, ranked passage retrieval, and conversation history.</p>',
    unsafe_allow_html=True,
)

active_sources = list(st.session_state["documents"].keys())
if st.session_state["pasted_notes"].strip():
    active_sources.append("Pasted Notes")
if active_sources:
    pills = "".join(f'<span class="source-pill">{s}</span>' for s in active_sources)
    st.markdown(pills, unsafe_allow_html=True)

if not active_chat["messages"]:
    st.markdown(
        """
        <div class="empty-state">
          <p class="empty-title">Start a conversation</p>
          <p class="empty-copy">Upload reference files in the sidebar, paste notes, or ask a question directly below.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.button("Try starter prompt", on_click=draw_starter)

for msg in active_chat["messages"]:
    with st.chat_message(msg["role"]):
        st.write(msg["content"])
        if msg["role"] == "assistant" and msg.get("sources"):
            with st.expander("Sources used"):
                for chunk in msg["sources"]:
                    st.caption(f"**{chunk['source']}**")
                    st.write(chunk["text"])

if active_chat["messages"] and active_chat["messages"][-1]["role"] == "assistant":
    if st.button("Regenerate last response"):
        last_user = next(
            (m["content"] for m in reversed(active_chat["messages"]) if m["role"] == "user"),
            None,
        )
        if last_user:
            active_chat["messages"].pop()
            with st.chat_message("assistant"):
                try:
                    with st.spinner("Regenerating…"):
                        answer, chunks = generate_answer(last_user, active_chat["messages"])
                    st.write_stream(stream_text(answer))
                    active_chat["messages"].append(
                        {"role": "assistant", "content": answer, "sources": chunks}
                    )
                except Exception:
                    st.error("Unable to regenerate right now. Please try again.")
            st.rerun()

typed_prompt = st.chat_input("Message Q&A Assistant…")
active_prompt = typed_prompt or st.session_state.pop("queued_prompt", None)

if active_prompt:
    prompt = active_prompt.strip()
    if prompt:
        if not active_chat["messages"]:
            active_chat["title"] = prompt[:34] + ("…" if len(prompt) > 34 else "")
        active_chat["messages"].append({"role": "user", "content": prompt})

        with st.chat_message("user"):
            st.write(prompt)

        with st.chat_message("assistant"):
            try:
                with st.spinner("Thinking…"):
                    answer, chunks = generate_answer(prompt, active_chat["messages"])
                st.write_stream(stream_text(answer))
                if chunks:
                    with st.expander("Sources used"):
                        for chunk in chunks:
                            st.caption(f"**{chunk['source']}**")
                            st.write(chunk["text"])
                active_chat["messages"].append(
                    {"role": "assistant", "content": answer, "sources": chunks}
                )
            except Exception:
                st.error("Unable to answer right now. Please try again.")

st.markdown(
    f'<p class="footer-note">Model: {MODEL_ID}. Conversations persist for your current session; export anytime from the sidebar.</p>',
    unsafe_allow_html=True,
)
