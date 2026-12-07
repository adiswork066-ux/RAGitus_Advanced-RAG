import sys, os
sys.path.insert(0, r"C:\advanced-rag")

import time, json, re
import streamlit as st
import requests
import streamlit.components.v1 as components

API = os.getenv("API_URL", "http://localhost:8000")

st.set_page_config(page_title="RAGitus", layout="wide", initial_sidebar_state="expanded")

# ── Session State ─────────────────────────────────────────────────────────
if "messages" not in st.session_state:
    st.session_state.messages = []
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []  # list of past conversations
if "view" not in st.session_state:
    st.session_state.view = "chat"
if "dark_mode" not in st.session_state:
    st.session_state.dark_mode = False
if "active_doc" not in st.session_state:
    st.session_state.active_doc = None

def set_view(v):
    st.session_state.view = v

def toggle_theme():
    st.session_state.dark_mode = not st.session_state.dark_mode

def new_chat():
    if st.session_state.messages:
        st.session_state.chat_history.append(list(st.session_state.messages))
    st.session_state.messages = []
    requests.post(f"{API}/reset_memory")

def reset_memory():
    st.session_state.messages = []
    requests.post(f"{API}/reset_memory")

def format_time(ts):
    from datetime import datetime
    return datetime.fromtimestamp(ts).strftime("%I:%M %p")

# ── Theme ─────────────────────────────────────────────────────────────────
if st.session_state.dark_mode:
    T = {
        "bg": "#0B0B0F", "sidebar_bg": "#111114", "border": "#232329",
        "surface": "#17171C", "surface_hover": "#1E1E24",
        "text": "#F3F4F6", "text_dim": "#9CA3AF", "text_faint": "#6B7280",
        "bubble_user_bg": "#F3F4F6", "bubble_user_text": "#111827",
        "input_bg": "#17171C", "accent": "#F3F4F6", "accent_text": "#111827",
        "progress_bg": "#232329", "progress_fill": "#F3F4F6",
    }
else:
    T = {
        "bg": "#FAFAFB", "sidebar_bg": "#FFFFFF", "border": "#ECECEE",
        "surface": "#FFFFFF", "surface_hover": "#F3F4F6",
        "text": "#111827", "text_dim": "#6B7280", "text_faint": "#9CA3AF",
        "bubble_user_bg": "#111827", "bubble_user_text": "#FFFFFF",
        "input_bg": "#FFFFFF", "accent": "#111827", "accent_text": "#FFFFFF",
        "progress_bg": "#ECECEE", "progress_fill": "#111827",
    }

# ── CSS ───────────────────────────────────────────────────────────────────
st.markdown(f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@300;400;500;600;700&display=swap');
html, body, [class*="css"] {{
    font-family: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, sans-serif !important;
}}
[data-testid="stAppViewContainer"] {{ background-color: {T['bg']} !important; }}
[data-testid="stHeader"] {{ background-color: transparent !important; }}
.block-container {{ padding-top: 1rem !important; }}
footer {{ display: none !important; }}

[data-testid="stSidebar"] {{
    background-color: {T['sidebar_bg']} !important;
    border-right: 1px solid {T['border']} !important;
    width: 92px !important;
}}
[data-testid="stSidebar"] > div:first-child {{
    padding: 16px 8px !important;
    display: flex; flex-direction: column; align-items: center; height: 100%;
}}
.sidebar-brand-logo {{
    display: flex; justify-content: center;
    margin-bottom: 24px; padding-top: 4px; color: {T['text']};
}}
.stSidebar button {{
    border: none !important; background: transparent !important;
    color: {T['text_dim']} !important; padding: 12px 0 !important;
    border-radius: 12px !important; font-size: 11px !important;
    font-weight: 500 !important; width: 100% !important;
    display: flex !important; flex-direction: column !important;
    align-items: center !important; gap: 5px !important;
    box-shadow: none !important; line-height: 1.2 !important;
}}
.stSidebar button:hover {{
    background: {T['surface_hover']} !important; color: {T['text']} !important;
}}
.sidebar-spacer {{ flex-grow: 1; }}
.sidebar-avatar {{
    width: 36px; height: 36px; border-radius: 10px;
    background: {T['accent']}; color: {T['accent_text']};
    display: flex; align-items: center; justify-content: center;
    font-size: 13px; font-weight: 600; position: relative; margin-top: 12px;
}}
.sidebar-avatar-dot {{
    position: absolute; bottom: -2px; right: -2px;
    width: 10px; height: 10px; border-radius: 50%;
    background: #10B981; border: 2px solid {T['sidebar_bg']};
}}
.status-pill {{
    display: inline-flex; align-items: center; gap: 8px;
    padding: 6px 16px; border-radius: 9999px;
    background: {T['surface']}; border: 1px solid {T['border']};
    font-size: 12px; color: {T['text_dim']};
}}
.status-dot {{ width: 7px; height: 7px; border-radius: 50%; background: #10B981; }}
.hero-wrapper {{ text-align: center; margin-top: 40px; margin-bottom: 32px; }}
.hero-title-group {{ display: flex; align-items: center; justify-content: center; gap: 16px; }}
.hero-brand-name {{ font-size: 64px; font-weight: 600; color: {T['text']}; letter-spacing: -0.03em; line-height: 1; }}
.hero-sub {{ font-size: 16px; color: {T['text_dim']}; margin-top: 12px; font-weight: 400; }}
.console-container {{ max-width: 720px; margin: 0 auto; padding: 0 20px; }}

[data-testid="stChatInput"] {{ padding: 0 !important; }}
[data-testid="stChatInput"] > div {{
    border-radius: 24px !important; border: 1px solid {T['border']} !important;
    background: {T['input_bg']} !important;
    box-shadow: 0 10px 25px -5px rgba(0,0,0,0.06) !important;
    padding: 16px 20px 14px 20px !important; min-height: 140px !important;
    display: flex !important; flex-direction: column !important; justify-content: space-between !important;
}}
[data-testid="stChatInput"] textarea {{ font-size: 15px !important; color: {T['text']} !important; background: transparent !important; }}
[data-testid="stChatInput"] textarea::placeholder {{ color: {T['text_faint']} !important; }}
[data-testid="stChatInput"] button {{
    border-radius: 50% !important; background-color: {T['accent']} !important;
    color: {T['accent_text']} !important; width: 40px !important; height: 40px !important; border: none !important;
}}

.file-upload-wrapper {{ position: relative; top: -52px; left: 18px; z-index: 10; width: fit-content; }}
[data-testid="stFileUploader"] {{ border: none !important; padding: 0 !important; background: transparent !important; }}
[data-testid="stFileUploader"] section {{ padding: 0 !important; min-height: unset !important; background: transparent !important; }}
[data-testid="stFileUploader"] section > div {{ padding: 0 !important; }}
[data-testid="stFileUploader"] button {{
    border-radius: 20px !important; border: 1px solid {T['border']} !important;
    background: {T['surface']} !important; color: {T['text_dim']} !important;
    font-size: 12px !important; font-weight: 500 !important; padding: 5px 14px !important;
}}

.progress-wrap {{
    max-width: 720px; margin: 12px auto 0; padding: 0 20px;
}}
.progress-label {{
    display: flex; justify-content: space-between; align-items: center;
    font-size: 12px; color: {T['text_dim']}; margin-bottom: 6px;
}}
.progress-pct {{ font-weight: 600; color: {T['text']}; }}
.progress-track {{
    width: 100%; height: 4px; background: {T['progress_bg']};
    border-radius: 9999px; overflow: hidden;
}}
.progress-fill {{
    height: 100%; background: {T['progress_fill']};
    border-radius: 9999px; transition: width 0.1s ease;
}}

.try-label {{ text-align: center; font-size: 12px; color: {T['text_faint']}; margin-top: -20px; margin-bottom: 16px; }}
.stButton > button {{
    border-radius: 20px !important; border: 1px solid {T['border']} !important;
    background: {T['surface']} !important; color: {T['text_dim']} !important;
    font-size: 12px !important; font-weight: 500 !important; padding: 6px 16px !important;
    box-shadow: 0 1px 2px rgba(0,0,0,0.02) !important;
}}
.stButton > button:hover {{ background: {T['surface_hover']} !important; color: {T['text']} !important; }}

.chat-header {{
    max-width: 720px; margin: 0 auto 8px; padding: 0 20px;
    display: flex; align-items: center; justify-content: space-between;
}}
.chat-header-left {{ display: flex; align-items: center; gap: 8px; }}
.active-doc-pill {{
    display: inline-flex; align-items: center; gap: 6px;
    padding: 5px 12px; border-radius: 9999px;
    background: {T['surface_hover']}; border: 1px solid {T['border']};
    font-size: 12px; color: {T['text_dim']}; font-weight: 500;
}}
.active-doc-dot {{ width: 6px; height: 6px; border-radius: 50%; background: #10B981; }}
.chat-header-right {{ display: flex; gap: 6px; }}
.action-btn {{
    padding: 5px 12px; border-radius: 9999px;
    border: 1px solid {T['border']}; background: {T['surface']};
    color: {T['text_dim']}; font-size: 11px; font-weight: 500;
    cursor: pointer; font-family: inherit;
}}
.action-btn:hover {{ background: {T['surface_hover']}; color: {T['text']}; }}

.chat-wrap {{ max-width: 720px; margin: 0 auto; padding: 16px 20px 80px; }}
.msg-user {{ display: flex; justify-content: flex-end; margin-bottom: 20px; }}
.msg-ai   {{ display: flex; justify-content: flex-start; margin-bottom: 20px; gap: 14px; }}
.bubble-user {{
    background: {T['bubble_user_bg']}; color: {T['bubble_user_text']};
    padding: 12px 18px; border-radius: 16px; font-size: 14px;
    line-height: 1.6; max-width: 75%;
}}
.bubble-ai {{
    background: {T['surface']}; color: {T['text']}; padding: 16px 20px;
    border-radius: 16px; font-size: 14px; line-height: 1.65;
    max-width: 82%; border: 1px solid {T['border']};
}}
.msg-meta {{
    font-size: 11px; color: {T['text_faint']};
    margin-top: 6px; display: flex; align-items: center; gap: 8px;
}}
.copy-btn {{
    background: none; border: none; cursor: pointer;
    color: {T['text_faint']}; font-size: 11px; padding: 0;
    font-family: inherit;
}}
.copy-btn:hover {{ color: {T['text_dim']}; }}
.source-badge {{
    display: inline-flex; align-items: center; gap: 5px; padding: 3px 8px;
    border-radius: 6px; background: {T['surface_hover']}; border: 1px solid {T['border']};
    font-size: 11px; color: {T['text_dim']}; margin-top: 8px;
}}
.ai-avatar {{
    width: 32px; height: 32px; border-radius: 8px;
    background: {T['surface_hover']}; border: 1px solid {T['border']};
    display: flex; align-items: center; justify-content: center;
    color: {T['text_dim']}; flex-shrink: 0; margin-top: 2px;
}}
.typing-bubble {{
    background: {T['surface']}; border: 1px solid {T['border']};
    padding: 16px 20px; border-radius: 16px;
    display: inline-flex; align-items: center; gap: 5px;
}}
.typing-dot {{
    width: 6px; height: 6px; border-radius: 50%; background: {T['text_faint']};
    animation: typing-bounce 1.1s infinite ease-in-out both;
}}
.typing-dot:nth-child(1) {{ animation-delay: -0.24s; }}
.typing-dot:nth-child(2) {{ animation-delay: -0.12s; }}
.typing-dot:nth-child(3) {{ animation-delay: 0s; }}
@keyframes typing-bounce {{
    0%, 80%, 100% {{ transform: scale(0.6); opacity: 0.4; }}
    40% {{ transform: scale(1); opacity: 1; }}
}}
.placeholder-panel {{
    max-width: 720px; margin: 60px auto 0; padding: 40px 32px;
    text-align: center; background: {T['surface']};
    border: 1px solid {T['border']}; border-radius: 16px; color: {T['text_dim']};
}}
.placeholder-panel h3 {{ color: {T['text']}; font-weight: 600; margin-bottom: 6px; }}
.doc-card {{
    padding: 14px 18px; border-radius: 12px;
    border: 1px solid {T['border']}; background: {T['surface']};
    margin-bottom: 10px; display: flex; align-items: center;
    justify-content: space-between;
}}
.doc-card.active-card {{
    border-color: {T['text']}; background: {T['surface_hover']};
}}
.doc-card-left {{ display: flex; align-items: center; gap: 10px; font-size: 13px; color: {T['text']}; }}
.doc-card-badge {{
    font-size: 10px; padding: 2px 8px; border-radius: 9999px;
    background: #10B981; color: #fff; font-weight: 600;
}}
[data-testid="stSelectbox"] > div > div {{
    border-radius: 10px !important; border: 1px solid {T['border']} !important;
    background: {T['surface']} !important; font-size: 13px !important; color: {T['text']} !important;
}}

.theme-toggle-btn button {{
    width: 36px !important; height: 36px !important; border-radius: 50% !important;
    padding: 0 !important; display: flex !important; align-items: center !important;
    justify-content: center !important; border: 1px solid {T['border']} !important;
    background: {T['surface']} !important; color: {T['text_dim']} !important;
    box-shadow: none !important;
}}
.theme-toggle-btn button:hover {{ background: {T['surface_hover']} !important; color: {T['text']} !important; }}
</style>
""", unsafe_allow_html=True)

# ── Icons ─────────────────────────────────────────────────────────────────
ICON_COL = '<svg width="44" height="44" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M4 22h16"/><path d="M6 18v-8"/><path d="M10 18v-8"/><path d="M14 18v-8"/><path d="M18 18v-8"/><path d="M12 2L2 7h20L12 2z"/></svg>'
ICON_COL_SM = '<svg width="26" height="26" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M4 22h16"/><path d="M6 18v-8"/><path d="M10 18v-8"/><path d="M14 18v-8"/><path d="M18 18v-8"/><path d="M12 2L2 7h20L12 2z"/></svg>'
ICON_DOC = '<svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M14.5 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V7.5L14.5 2z"/><polyline points="14 2 14 8 20 8"/></svg>'
ICON_AI = '<svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><circle cx="12" cy="12" r="10"/><path d="M12 16v-4M12 8h.01"/></svg>'
ICON_SUN = '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><circle cx="12" cy="12" r="5"/><path d="M12 1v2M12 21v2M4.22 4.22l1.42 1.42M18.36 18.36l1.42 1.42M1 12h2M21 12h2M4.22 19.78l1.42-1.42M18.36 5.64l1.42-1.42"/></svg>'
ICON_MOON = '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M21 12.79A9 9 0 1 1 11.21 3 7 7 0 0 0 21 12.79z"/></svg>'

SIDEBAR_ITEMS = [
    ("chat", "Chat"), ("documents", "Docs"), ("history", "History"),
    ("prompts", "Prompts"), ("analytics", "Analytics"), ("settings", "Settings"),
]

# ── Fetch Documents ───────────────────────────────────────────────────────
try:
    res = requests.get(f"{API}/documents", timeout=3)
    docs = res.json().get("documents", []) if res.ok else []
    api_online = res.ok
except requests.exceptions.RequestException:
    docs = []
    api_online = False

# Set active doc
if docs and st.session_state.active_doc not in docs:
    st.session_state.active_doc = docs[0]
selected_doc = st.session_state.active_doc

# ── Sidebar ───────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown(f'<div class="sidebar-brand-logo">{ICON_COL_SM}</div>', unsafe_allow_html=True)
    for key, label in SIDEBAR_ITEMS:
        if st.button(label, use_container_width=True, key=f"nav_{key}"):
            set_view(key)
            st.rerun()
    st.markdown('<div class="sidebar-spacer"></div>', unsafe_allow_html=True)
    if st.button("Help", use_container_width=True, key="nav_help"):
        set_view("help")
        st.rerun()
    st.markdown('<div class="sidebar-avatar">A<div class="sidebar-avatar-dot"></div></div>', unsafe_allow_html=True)

# ── Header ────────────────────────────────────────────────────────────────
status_text = "All systems operational" if api_online else "Backend unreachable"
status_color = "#10B981" if api_online else "#EF4444"

h1, h2, h3 = st.columns([1, 2, 1])
with h2:
    st.markdown(f"""
    <div class="status-pill" style="margin:0 auto;width:fit-content;">
      <div class="status-dot" style="background:{status_color};"></div>
      <span>System status: <span style="color:{status_color};font-weight:500;">{status_text}</span></span>
    </div>""", unsafe_allow_html=True)
with h3:
    hc1, hc2, _ = st.columns([1, 1, 2])
    with hc1:
        st.markdown('<div class="theme-toggle-btn">', unsafe_allow_html=True)
        theme_clicked = st.button("Theme", key="theme_btn", help="Toggle theme")
        st.markdown('</div>', unsafe_allow_html=True)
        if theme_clicked:
            toggle_theme()
            st.rerun()

# ── Custom progress bar helper ────────────────────────────────────────────
progress_placeholder = st.empty()

def render_progress(pct: int, label: str):
    progress_placeholder.markdown(f"""
    <div class="progress-wrap">
      <div class="progress-label">
        <span>{label}</span>
        <span class="progress-pct">{pct}%</span>
      </div>
      <div class="progress-track">
        <div class="progress-fill" style="width:{pct}%;"></div>
      </div>
    </div>""", unsafe_allow_html=True)

def stream_upload(uploaded_file, on_event=None):
    """Upload a PDF to the API and return (ok, collection_name, error_msg)."""
    uploaded_file.seek(0)
    upload_ok = False
    collection_name = None
    error_msg = None
    try:
        with requests.post(
            f"{API}/upload",
            files={"file": (uploaded_file.name, uploaded_file, "application/pdf")},
            stream=True,
            timeout=3600,
        ) as r:
            if not r.ok:
                try:
                    detail = r.json().get("detail", r.text)
                except ValueError:
                    detail = r.text
                return False, None, f"HTTP {r.status_code}: {detail}"

            for line in r.iter_lines():
                if not line:
                    continue
                try:
                    data = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if on_event is not None:
                    on_event(data)
                stage = data.get("stage", "")
                if stage == "done":
                    upload_ok = True
                    collection_name = data.get("collection")
                elif stage == "error":
                    error_msg = data.get("msg", "Unknown ingestion error.")
                    break
    except requests.exceptions.RequestException as e:
        return False, None, str(e)

    if not upload_ok and not error_msg:
        error_msg = "Stream ended before ingestion completed."
    return upload_ok, collection_name, error_msg

# ── VIEW: DOCUMENTS ───────────────────────────────────────────────────────
if st.session_state.view == "documents":
    st.markdown('<div style="max-width:720px;margin:32px auto;padding:0 20px;">', unsafe_allow_html=True)
    st.markdown(f'<h3 style="color:{T["text"]};font-weight:600;margin-bottom:6px;">Documents</h3>', unsafe_allow_html=True)
    st.markdown(f'<p style="color:{T["text_dim"]};font-size:13px;margin-bottom:20px;">{len(docs)} document(s) indexed</p>', unsafe_allow_html=True)

    if docs:
        for doc in docs:
            is_active = doc == selected_doc
            badge = '<span class="doc-card-badge">Active</span>' if is_active else ""
            st.markdown(f"""
            <div class="doc-card {'active-card' if is_active else ''}">
              <div class="doc-card-left">
                {ICON_DOC}&nbsp;&nbsp;{doc.replace("_", " ").title()}
              </div>
              {badge}
            </div>""", unsafe_allow_html=True)

        st.markdown(f'<p style="color:{T["text_dim"]};font-size:12px;margin-top:16px;">Switch active document:</p>', unsafe_allow_html=True)
        new_active = st.selectbox("", docs, index=docs.index(selected_doc) if selected_doc in docs else 0, label_visibility="collapsed")
        if new_active != st.session_state.active_doc:
            st.session_state.active_doc = new_active
            st.rerun()

        if st.button("Delete active document", key="del_doc"):
            requests.delete(f"{API}/document/{selected_doc}")
            st.session_state.active_doc = None
            st.rerun()
    else:
        st.markdown(f'<p style="color:{T["text_dim"]};">No documents indexed yet. Upload a PDF from the chat view.</p>', unsafe_allow_html=True)
    st.markdown('</div>', unsafe_allow_html=True)

# ── VIEW: HISTORY ─────────────────────────────────────────────────────────
elif st.session_state.view == "history":
    st.markdown('<div style="max-width:720px;margin:32px auto;padding:0 20px;">', unsafe_allow_html=True)
    st.markdown(f'<h3 style="color:{T["text"]};font-weight:600;margin-bottom:16px;">History</h3>', unsafe_allow_html=True)

    all_convos = st.session_state.chat_history + ([st.session_state.messages] if st.session_state.messages else [])

    if not all_convos:
        st.markdown(f'<p style="color:{T["text_dim"]};">No conversations yet.</p>', unsafe_allow_html=True)
    else:
        for ci, convo in enumerate(reversed(all_convos)):
            user_msgs = [m for m in convo if m["role"] == "user"]
            if not user_msgs:
                continue
            preview = user_msgs[0]["content"][:80] + ("..." if len(user_msgs[0]["content"]) > 80 else "")
            st.markdown(f"""
            <div class="doc-card" style="cursor:pointer;">
              <div class="doc-card-left" style="flex-direction:column;align-items:flex-start;gap:3px;">
                <span style="font-size:13px;color:{T['text']};">{preview}</span>
                <span style="font-size:11px;color:{T['text_faint']};">{len(user_msgs)} message(s)</span>
              </div>
            </div>""", unsafe_allow_html=True)
    st.markdown('</div>', unsafe_allow_html=True)

# ── VIEW: ANALYTICS ───────────────────────────────────────────────────────
elif st.session_state.view == "analytics":
    st.markdown('<div style="max-width:720px;margin:32px auto;padding:0 20px;">', unsafe_allow_html=True)
    st.markdown(f'<h3 style="color:{T["text"]};font-weight:600;margin-bottom:16px;">Analytics</h3>', unsafe_allow_html=True)
    total_msgs = sum(len(c) for c in st.session_state.chat_history) + len(st.session_state.messages)
    st.markdown(f"""
    <div style="display:grid;grid-template-columns:1fr 1fr 1fr;gap:12px;margin-top:8px;">
      <div class="doc-card" style="flex-direction:column;align-items:flex-start;">
        <span style="font-size:11px;color:{T['text_dim']};">Total messages</span>
        <span style="font-size:28px;font-weight:600;color:{T['text']};">{total_msgs}</span>
      </div>
      <div class="doc-card" style="flex-direction:column;align-items:flex-start;">
        <span style="font-size:11px;color:{T['text_dim']};">Documents</span>
        <span style="font-size:28px;font-weight:600;color:{T['text']};">{len(docs)}</span>
      </div>
      <div class="doc-card" style="flex-direction:column;align-items:flex-start;">
        <span style="font-size:11px;color:{T['text_dim']};">Conversations</span>
        <span style="font-size:28px;font-weight:600;color:{T['text']};">{len(st.session_state.chat_history) + (1 if st.session_state.messages else 0)}</span>
      </div>
    </div>""", unsafe_allow_html=True)
    st.markdown('</div>', unsafe_allow_html=True)

# ── VIEW: SETTINGS ────────────────────────────────────────────────────────
elif st.session_state.view == "settings":
    st.markdown('<div style="max-width:720px;margin:32px auto;padding:0 20px;">', unsafe_allow_html=True)
    st.markdown(f'<h3 style="color:{T["text"]};font-weight:600;margin-bottom:16px;">Settings</h3>', unsafe_allow_html=True)
    st.markdown(f'<p style="color:{T["text_dim"]};font-size:13px;">Theme</p>', unsafe_allow_html=True)
    if st.button(f"Switch to {'light' if st.session_state.dark_mode else 'dark'} mode"):
        toggle_theme()
        st.rerun()
    st.markdown(f'<p style="color:{T["text_dim"]};font-size:13px;margin-top:16px;">API endpoint</p>', unsafe_allow_html=True)
    st.code(API)
    st.markdown('</div>', unsafe_allow_html=True)

# ── VIEW: PROMPTS / HELP ──────────────────────────────────────────────────
elif st.session_state.view == "prompts":
    st.markdown('<div class="placeholder-panel"><h3>Prompts</h3><p>Saved prompt templates will appear here.</p></div>', unsafe_allow_html=True)

elif st.session_state.view == "help":
    st.markdown('<div class="placeholder-panel"><h3>Help</h3><p>RAGitus — upload PDFs, then ask questions grounded in their content.</p></div>', unsafe_allow_html=True)

# ── VIEW: CHAT ────────────────────────────────────────────────────────────
else:
    import time as _time

    def run_query(user_query, doc_for_query):
        st.markdown(f'<div class="msg-user"><div class="bubble-user">{user_query}</div></div>', unsafe_allow_html=True)

        if not doc_for_query:
            st.session_state.messages.append({"role": "user", "content": user_query, "ts": _time.time()})
            st.session_state.messages.append({"role": "assistant", "content": "No document is indexed yet. Upload a PDF first.", "ts": _time.time()})
            st.rerun()
            return

        thinking_ph = st.empty()
        thinking_ph.markdown(f'<div class="msg-ai"><div class="ai-avatar">{ICON_AI}</div><div class="typing-bubble"><span class="typing-dot"></span><span class="typing-dot"></span><span class="typing-dot"></span></div></div>', unsafe_allow_html=True)

        answer_text = ""
        answer_ph = None
        try:
            with requests.post(f"{API}/ask", json={"question": user_query, "collection": doc_for_query}, stream=True, timeout=120) as r:
                if not r.ok:
                    answer_text = f"Request failed ({r.status_code})"
                    thinking_ph.empty()
                else:
                    for chunk in r.iter_content(chunk_size=None, decode_unicode=True):
                        if not chunk:
                            continue
                        for tok in re.findall(r"\S+\s*|\s+", chunk):
                            if not tok:
                                continue
                            if answer_ph is None:
                                thinking_ph.empty()
                                answer_ph = st.empty()
                            answer_text += tok
                            answer_ph.markdown(f"""
                            <div class="msg-ai">
                              <div class="ai-avatar">{ICON_AI}</div>
                              <div><div class="bubble-ai">{answer_text}▌</div></div>
                            </div>""", unsafe_allow_html=True)
                            time.sleep(0.04)
        except requests.exceptions.RequestException as e:
            thinking_ph.empty()
            answer_text = f"Connection error: {e}"

        if answer_ph:
            answer_ph.markdown(f"""
            <div class="msg-ai">
              <div class="ai-avatar">{ICON_AI}</div>
              <div>
                <div class="bubble-ai">{answer_text}</div>
                <div class="msg-meta">
                  <span>{_time.strftime("%I:%M %p")}</span>
                  <span>{ICON_DOC} {doc_for_query}</span>
                </div>
              </div>
            </div>""", unsafe_allow_html=True)

        ts = _time.time()
        st.session_state.messages.append({"role": "user", "content": user_query, "ts": ts})
        st.session_state.messages.append({"role": "assistant", "content": answer_text or "No response.", "ts": ts})
        st.rerun()

    # ── Landing (no messages) ──
    if not st.session_state.messages:
        st.markdown(f"""
        <div class="hero-wrapper">
          <div class="hero-title-group">
            <div style="color:{T['text']}">{ICON_COL}</div>
            <div class="hero-brand-name">RAGitus</div>
          </div>
          <div class="hero-sub">Precision context. Unbounded answers.</div>
        </div>""", unsafe_allow_html=True)

        st.markdown('<div class="console-container">', unsafe_allow_html=True)
        query = st.chat_input("Ask anything. Your AI research assistant is ready.")

        st.markdown('<div class="file-upload-wrapper">', unsafe_allow_html=True)
        uploaded = st.file_uploader("Add files", type=["pdf"], label_visibility="collapsed")
        st.markdown('</div>', unsafe_allow_html=True)

        if uploaded:
            if st.button("Ingest PDF", use_container_width=True, key="ingest_btn"):
                current_pct = [0]

                def smooth_progress(target_pct, label):
                    target_pct = max(current_pct[0], min(target_pct, 100))
                    for p in range(current_pct[0] + 1, target_pct + 1):
                        render_progress(p, label)
                        time.sleep(0.02)
                    current_pct[0] = target_pct

                def handle_event(data):
                    stage = data.get("stage", "")
                    pct = data.get("pct", 0)
                    msg = data.get("msg", "")
                    if stage == "parsing":
                        smooth_progress(int(pct * 0.20), f"Parsing — {msg}")
                    elif stage == "chunking":
                        smooth_progress(20 + int(pct * 0.10), f"Chunking — {msg}")
                    elif stage == "embedding":
                        smooth_progress(30 + int(pct * 0.50), f"Embedding — {msg}")
                    elif stage == "tables":
                        smooth_progress(80 + int(pct * 0.10), f"Tables — {msg}")
                    elif stage == "indexing":
                        smooth_progress(90 + int(pct * 0.09), f"Indexing — {msg}")
                    elif stage == "done":
                        smooth_progress(100, f"Done — {msg}")

                status_ph = st.empty()
                ok, collection_name, error_msg = stream_upload(uploaded, on_event=handle_event)
                if ok:
                    if collection_name:
                        st.session_state.active_doc = collection_name
                    status_ph.success("Ready")
                    st.rerun()
                else:
                    status_ph.error(f"Upload failed: {error_msg}")

        st.markdown('<div class="try-label">Try asking about</div>', unsafe_allow_html=True)
        c1, c2, c3, c4 = st.columns(4)
        pill_query = None
        with c1:
            if st.button("Research papers", use_container_width=True): pill_query = "Summarize key findings in the research papers."
        with c2:
            if st.button("Technical docs", use_container_width=True): pill_query = "Explain the technical architecture described."
        with c3:
            if st.button("Company data", use_container_width=True): pill_query = "Extract key operational and company data."
        with c4:
            if st.button("Market analysis", use_container_width=True): pill_query = "Provide a market analysis breakdown."

        st.markdown('</div>', unsafe_allow_html=True)

        active_query = query or pill_query
        if active_query:
            if not selected_doc and docs:
                st.session_state.active_doc = docs[0]
                selected_doc = docs[0]
            st.markdown('<div class="chat-wrap">', unsafe_allow_html=True)
            run_query(active_query, selected_doc)
            st.markdown('</div>', unsafe_allow_html=True)

    # ── Active chat ──
    else:
        # Document selector + action buttons
        doc_display = selected_doc.replace("_", " ").title() if selected_doc else "No document"
        st.markdown(f"""
        <div class="chat-header">
          <div class="chat-header-left">
            <div class="active-doc-pill">
              <div class="active-doc-dot"></div>
              {ICON_DOC}&nbsp;{doc_display}
            </div>
          </div>
        </div>""", unsafe_allow_html=True)

        # Doc switcher + action buttons
        hdr1, hdr2, hdr3, hdr4 = st.columns([3, 1, 1, 1])
        with hdr1:
            if len(docs) > 1:
                new_doc = st.selectbox("", docs, index=docs.index(selected_doc) if selected_doc in docs else 0, label_visibility="collapsed", key="doc_switcher")
                if new_doc != st.session_state.active_doc:
                    st.session_state.active_doc = new_doc
                    st.rerun()
        with hdr2:
            if st.button("New chat", key="new_chat_btn"):
                new_chat()
                st.rerun()
        with hdr3:
            if st.button("Reset memory", key="reset_mem_btn"):
                reset_memory()
                st.rerun()
        with hdr4:
            uploaded_chat = st.file_uploader("", type=["pdf"], label_visibility="collapsed", key="chat_upload")
            if uploaded_chat:
                with st.spinner("Uploading..."):
                    ok, collection_name, error_msg = stream_upload(uploaded_chat)
                if ok:
                    if collection_name:
                        st.session_state.active_doc = collection_name
                    st.rerun()
                else:
                    st.error(f"Upload failed: {error_msg}")

        # Messages
        st.markdown('<div class="chat-wrap">', unsafe_allow_html=True)
        for msg in st.session_state.messages:
            ts_str = _time.strftime("%I:%M %p", _time.localtime(msg.get("ts", _time.time())))
            if msg["role"] == "user":
                st.markdown(f"""
                <div class="msg-user">
                  <div>
                    <div class="bubble-user">{msg["content"]}</div>
                    <div class="msg-meta" style="justify-content:flex-end;">{ts_str}</div>
                  </div>
                </div>""", unsafe_allow_html=True)
            else:
                st.markdown(f"""
                <div class="msg-ai">
                  <div class="ai-avatar">{ICON_AI}</div>
                  <div>
                    <div class="bubble-ai">{msg["content"]}</div>
                    <div class="msg-meta">
                      <span>{ts_str}</span>
                      <span class="source-badge">{ICON_DOC} {selected_doc or 'Document'}</span>
                    </div>
                  </div>
                </div>""", unsafe_allow_html=True)

        query = st.chat_input("Ask a follow-up question...")
        if query:
            run_query(query, selected_doc)

        st.markdown('</div>', unsafe_allow_html=True)