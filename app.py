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
    ("Summarize notes", "Summarize the key takeaways from my uploaded notes in three bullet points."),
    ("Explain concepts", "Compare supervised and unsupervised learning in plain language."),
    ("Spot risks", "What are the most important risks or assumptions mentioned in the document?"),
    ("Demo prep", "Give three practical steps to prepare for a technical product demo."),
    ("Metric clarity", "What is the difference between precision and recall in classification?"),
    ("Client follow-up", "Draft a concise two-line follow-up after a client discovery call."),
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

      [data-testid="stSidebar"] .block-container {
        padding-top: 1.5rem;
        padding-bottom: 2rem;
      }

      .block-container {
        max-width: 780px;
        padding-top: 1.6rem;
        padding-bottom: 6.5rem;
      }

      .studio-header {
        display: flex;
        justify-content: space-between;
        align-items: flex-end;
        gap: 1rem;
        padding-bottom: 1.1rem;
        margin-bottom: 1.4rem;
        border-bottom: 1px solid #E2DFD7;
      }

      .brand {
        font-size: 0.7rem;
        letter-spacing: 0.16em;
        text-transform: uppercase;
        color: #6B6A65;
        margin-bottom: 0.25rem;
        font-weight: 600;
      }

      .app-title {
        font-size: 1.75rem;
        font-weight: 600;
        letter-spacing: -0.025em;
        color: #141413;
        margin: 0;
        line-height: 1.15;
      }

      .app-sub {
        font-size: 0.9rem;
        color: #5E5D58;
        margin: 0.3rem 0 0 0;
      }

      .mode-badge {
        background: #FFFFFF;
        border: 1px solid #DCDAD2;
        border-radius: 999px;
        padding: 0.35rem 0.8rem;
        font-size: 0.76rem;
        color: #3F3E3A;
        white-space: nowrap;
      }

      .source-strip {
        display: flex;
        flex-wrap: wrap;
        gap: 0.4rem;
        margin-bottom: 1.25rem;
      }

      .source-pill {
        background: #FFFFFF;
        border: 1px solid #DCDAD2;
        border-radius: 999px;
        padding: 0.22rem 0.68rem;
        font-size: 0.75rem;
        color: #2E2D2A;
      }

      .hero-card {
        background: #FFFFFF;
        border: 1px solid #E2DFD7;
        border-radius: 16px;
        padding: 1.6rem 1.75rem;
        margin-bottom: 1rem;
      }

      .hero-card h3 {
        font-size: 1.12rem;
        font-weight: 600;
        margin: 0 0 0.35rem 0;
        color: #141413;
      }

      .hero-card p {
        font-size: 0.92rem;
        color: #5E5D58;
        margin: 0;
        line-height: 1.5;
      }

      .msg-user {
        background: #EAE6DD;
        border: 1px solid #DDD8CE;
        border-radius: 14px;
        padding: 0.9rem 1.15rem;
        margin: 0.65rem 0;
        color: #141413;
        line-height: 1.55;
      }

      .msg-assistant {
        background: #FFFFFF;
        border: 1px solid #E2DFD7;
        border-left: 3px solid #141413;
        border-radius: 14px;
        padding: 1rem 1.2rem;
        margin: 0.65rem 0;
        color: #141413;
        line-height: 1.6;
      }

      .msg-role {
        font-size: 0.7rem;
        letter-spacing: 0.12em;
        text-transform: uppercase;
        color: #72706A;
        margin-bottom: 0.35rem;
        font-weight: 600;
      }

      .stButton > button[kind="primary"] {
        background: #141413 !important;
        color: #F6F5F1 !important;
        border: none !important;
        border-radius: 10px !important;
        font-weight: 500 !important;
      }

      .stButton > button {
        border-radius: 10px !important;
      }

      .footer-note {
        margin-top: 2rem;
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


def _build_deck(exclude: str | None = None) -> list[tuple[str, str]]:
    deck = STARTER_PROMPTS.copy()
    random.shuffle(deck)
    if exclude and len(deck) > 1 and deck[-1][1] == exclude:
        deck[0], deck[-1] = deck[-1], deck[0]
    return deck


def init_state() -> None:
    if "conversations" not in st.session_state:
        first = _new_conversation()
        st.session_state["conversations"] = [first]
        st.session_state["active_chat_id"] = first["id"]
    st.session_state.setdefault("documents", {})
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


def queue_prompt(prompt_text: str, from_deck: bool = False) -> None:
    if from_deck:
        st.session_state["last_starter"] = prompt_text
    st.session_state["queued_prompt"] = prompt_text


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
    stop = {
        "the", "and", "for", "that", "with", "this", "from",
        "are", "was", "were", "have", "what", "into", "your",
    }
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
        overlap = len(q_tokens & tokenize(chunk["text"]))
        score = overlap / max(len(q_tokens), 1)
        scored.append((score, chunk))

    scored.sort(key=lambda item: item[0], reverse=True)
    return [item[1] for item in scored[:TOP_K_CHUNKS]]


def format_history(messages: list[dict], limit: int = 4) -> str:
    recent = messages[-limit:]
    lines = [
        f"{'User' if m['role'] == 'user' else 'Assistant'}: {m['content']}"
        for m in recent
    ]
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
        joined = "\n---\n".join(f"[{c['source']}] {c['text']}" for c in matched_chunks)
        if mode == "Strict from files":
            parts.append(
                "Answer strictly using the reference excerpts below. "
                "If not present, state that it is not in the provided files."
            )
        else:
            parts.append(
                "Answer clearly and concisely, prioritizing the reference excerpts below."
            )
        parts.append(f"Reference excerpts:\n{joined}")
    else:
        parts.append("Answer clearly, accurately, and concisely.")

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
        time.sleep(0.015)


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
    st.markdown('<div class="brand">Ahuvbethel</div>', unsafe_allow_html=True)
    if st.button("+ New chat", type="primary", use_container_width=True):
        create_chat()
        st.rerun()

    st.markdown("##### History")
    for chat in st.session_state["conversations"]:
        is_active = chat["id"] == active_chat["id"]
        c_open, c_del = st.columns([6, 1], vertical_alignment="center")
        prefix = "▪ " if is_active else ""
        if c_open.button(
            f"{prefix}{chat['title']}",
            key=f"open_{chat['id']}",
            use_container_width=True,
            type="secondary",
        ):
            st.session_state["active_chat_id"] = chat["id"]
            st.rerun()
        if c_del.button("×", key=f"del_{chat['id']}", help="Delete thread"):
            delete_chat(chat["id"])
            st.rerun()

    st.divider()
    st.markdown("##### Sources")
    uploaded_files = st.file_uploader(
        "Upload files",
        type=["pdf", "docx", "txt", "md", "csv"],
        accept_multiple_files=True,
        label_visibility="collapsed",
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
                    st.warning(f"No readable text in {f.name}.")

    for fname in list(st.session_state["documents"].keys()):
        c_name, c_rm = st.columns([6, 1], vertical_alignment="center")
        c_name.caption(fname)
        if c_rm.button("×", key=f"rm_{fname}", help=f"Remove {fname}"):
            del st.session_state["documents"][fname]
            st.rerun()

    st.text_area(
        "Reference notes",
        key="pasted_notes",
        height=95,
        max_chars=MAX_PASTED_CHARS,
        placeholder="Paste notes or excerpts…",
        label_visibility="collapsed",
    )

    st.divider()
    st.markdown("##### Controls")
    st.radio(
        "Grounding",
        ["Grounded + general", "Strict from files"],
        key="grounding_mode",
        label_visibility="collapsed",
    )
    st.slider("Max tokens", 80, 380, key="max_tokens", step=20)

    if active_chat["messages"]:
        st.divider()
        d1, d2 = st.columns(2)
        d1.download_button(
            "JSON",
            data=json.dumps(active_chat, indent=2),
            file_name=f"{active_chat['id']}-chat.json",
            mime="application/json",
            use_container_width=True,
        )
        d2.download_button(
            "Markdown",
            data=export_markdown(active_chat),
            file_name=f"{active_chat['id']}-chat.md",
            mime="text/markdown",
            use_container_width=True,
        )

active_sources = list(st.session_state["documents"].keys())
if st.session_state["pasted_notes"].strip():
    active_sources.append("Pasted Notes")

st.markdown(
    f"""
    <div class="studio-header">
      <div>
        <div class="brand">Ahuvbethel · Studio</div>
        <h1 class="app-title">Q&amp;A Assistant</h1>
        <p class="app-sub">Ask questions across multi-turn threads and uploaded reference material.</p>
      </div>
      <div class="mode-badge">{st.session_state["grounding_mode"]}</div>
    </div>
    """,
    unsafe_allow_html=True,
)

if active_sources:
    pills = "".join(f'<span class="source-pill">{s}</span>' for s in active_sources)
    st.markdown(f'<div class="source-strip">{pills}</div>', unsafe_allow_html=True)

if not active_chat["messages"]:
    st.markdown(
        """
        <div class="hero-card">
          <h3>What would you like to unpack?</h3>
          <p>Attach a PDF, DOCX, TXT, MD, or CSV in the sidebar to ground answers in your own material, or start with a prompt below.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    visible_starters = [
        item for item in STARTER_PROMPTS if item[1] != st.session_state["last_starter"]
    ][:4]
    row1 = st.columns(2)
    row2 = st.columns(2)
    grid_cols = [row1[0], row1[1], row2[0], row2[1]]
    for col, (title, prompt_text) in zip(grid_cols, visible_starters):
        if col.button(title, key=f"starter_{title}", use_container_width=True):
            queue_prompt(prompt_text, from_deck=True)
            st.rerun()

for msg in active_chat["messages"]:
    if msg["role"] == "user":
        st.markdown(
            f'<div class="msg-user"><div class="msg-role">You</div>{msg["content"]}</div>',
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            f'<div class="msg-assistant"><div class="msg-role">Assistant</div>{msg["content"]}</div>',
            unsafe_allow_html=True,
        )
        if msg.get("sources"):
            with st.expander("Retrieved excerpts"):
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
            try:
                with st.spinner("Regenerating…"):
                    answer, chunks = generate_answer(last_user, active_chat["messages"])
                active_chat["messages"].append(
                    {"role": "assistant", "content": answer, "sources": chunks}
                )
                st.rerun()
            except Exception:
                st.error("Unable to regenerate right now. Please try again.")

typed_prompt = st.chat_input("Ask a question or reference your uploaded files…")
active_prompt = typed_prompt or st.session_state.pop("queued_prompt", None)

if active_prompt:
    prompt = active_prompt.strip()
    if prompt:
        if not active_chat["messages"]:
            active_chat["title"] = prompt[:32] + ("…" if len(prompt) > 32 else "")
        active_chat["messages"].append({"role": "user", "content": prompt})

        st.markdown(
            f'<div class="msg-user"><div class="msg-role">You</div>{prompt}</div>',
            unsafe_allow_html=True,
        )

        try:
            with st.spinner("Thinking…"):
                answer, chunks = generate_answer(prompt, active_chat["messages"])
            placeholder = st.empty()
            streamed = ""
            for token in stream_text(answer):
                streamed += token
                placeholder.markdown(
                    f'<div class="msg-assistant"><div class="msg-role">Assistant</div>{streamed}</div>',
                    unsafe_allow_html=True,
                )
            if chunks:
                with st.expander("Retrieved excerpts"):
                    for chunk in chunks:
                        st.caption(f"**{chunk['source']}**")
                        st.write(chunk["text"])
            active_chat["messages"].append(
                {"role": "assistant", "content": answer, "sources": chunks}
            )
        except Exception:
            st.error("Unable to answer right now. Please try again.")

st.markdown(
    f'<p class="footer-note">Model: {MODEL_ID} · Session-scoped history · Export JSON or Markdown from the sidebar.</p>',
    unsafe_allow_html=True,
)
