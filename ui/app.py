import sys, os
sys.path.insert(0, r"C:\advanced-rag")

import html as _html
import time, json, re, uuid
import pandas as pd
import streamlit as st
import requests
import streamlit.components.v1 as components

API = os.getenv("API_URL", "http://localhost:8000")
UPLOAD_TYPES = ["pdf", "docx", "xlsx", "xlsm", "csv", "txt", "md", "markdown", "json", "png", "jpg", "jpeg", "webp"]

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
if "session_id" not in st.session_state:
    st.session_state.session_id = str(uuid.uuid4())
if "admin_token" not in st.session_state:
    st.session_state.admin_token = ""

def set_view(v):
    st.session_state.view = v

def toggle_theme():
    st.session_state.dark_mode = not st.session_state.dark_mode

def new_chat():
    if st.session_state.messages:
        st.session_state.chat_history.append(list(st.session_state.messages))
    st.session_state.messages = []
    requests.post(f"{API}/reset_memory", json={"session_id": st.session_state.session_id})

def reset_memory():
    st.session_state.messages = []
    requests.post(f"{API}/reset_memory", json={"session_id": st.session_state.session_id})

def _get_display_tz():
    from datetime import timedelta, timezone
    tz_name = os.getenv("APP_TIMEZONE", "Asia/Kolkata")
    try:
        from zoneinfo import ZoneInfo
        return ZoneInfo(tz_name)
    except Exception:
        return timezone(timedelta(hours=5, minutes=30))


_DISPLAY_TZ = _get_display_tz()


def format_time(ts):
    from datetime import datetime
    return datetime.fromtimestamp(ts, tz=_DISPLAY_TZ).strftime("%I:%M %p")

# ── Theme ─────────────────────────────────────────────────────────────────
if st.session_state.dark_mode:
    T = {
        "bg": "#0B0B0F", "sidebar_bg": "#111114", "border": "#262730",
        "surface": "#15161C", "surface_hover": "#1E2028",
        "text": "#F9FAFB", "body_text": "#D1D5DB", "text_dim": "#9CA3AF", "text_faint": "#6B7280",
        "bubble_user_bg": "#F3F4F6", "bubble_user_text": "#111827",
        "input_bg": "#17171C", "accent": "#F3F4F6", "accent_text": "#111827",
        "progress_bg": "#232329", "progress_fill": "#F3F4F6",
        "callout_bg": "rgba(59, 130, 246, 0.08)", "callout_border": "#60A5FA",
        "table_head_bg": "#1C1E26", "table_stripe": "rgba(255, 255, 255, 0.025)",
        "pill_bg": "rgba(16, 185, 129, 0.12)", "pill_text": "#6EE7B7", "pill_border": "rgba(16, 185, 129, 0.28)",
        "kpi_bg": "#1A1C24", "code_bg": "rgba(255, 255, 255, 0.08)",
    }
else:
    T = {
        "bg": "#FAFAFB", "sidebar_bg": "#FFFFFF", "border": "#E5E7EB",
        "surface": "#FFFFFF", "surface_hover": "#F3F4F6",
        "text": "#0F172A", "body_text": "#334155", "text_dim": "#64748B", "text_faint": "#94A3B8",
        "bubble_user_bg": "#0F172A", "bubble_user_text": "#FFFFFF",
        "input_bg": "#FFFFFF", "accent": "#0F172A", "accent_text": "#FFFFFF",
        "progress_bg": "#ECECEE", "progress_fill": "#0F172A",
        "callout_bg": "rgba(37, 99, 235, 0.05)", "callout_border": "#2563EB",
        "table_head_bg": "#F1F5F9", "table_stripe": "#F8FAFC",
        "pill_bg": "rgba(16, 185, 129, 0.10)", "pill_text": "#047857", "pill_border": "rgba(16, 185, 129, 0.25)",
        "kpi_bg": "#F8FAFC", "code_bg": "#F1F5F9",
    }

# ── Fonts & CSS ─────────────────────────────────────────────────────────────
st.markdown(
    '<link rel="preconnect" href="https://fonts.googleapis.com">'
    '<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>'
    '<link href="https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@400;500;600;700&family=Plus+Jakarta+Sans:wght@400;500;600;700&family=Source+Serif+4:ital,opsz,wght@0,8..60,400..600;1,8..60,400..600&family=Space+Grotesk:wght@500;600;700&display=swap" rel="stylesheet">',
    unsafe_allow_html=True,
)
st.markdown(f"""<style>
html, body, [data-testid="stAppViewContainer"] {{
    font-family: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, sans-serif !important;
}}
.hero-brand-name, .ai-card-title {{
    font-family: 'Space Grotesk', sans-serif !important;
}}
[data-testid="stAppViewContainer"] {{ background-color: {T['bg']} !important; }}
[data-testid="stHeader"] {{ background-color: transparent !important; }}
[data-testid="stMainBlockContainer"],
.block-container {{
    max-width: 920px !important;
    margin: 0 auto !important;
    padding: 1.1rem 1.5rem 2.5rem !important;
}}
[data-testid="stHeader"] {{ background-color: transparent !important; }}
footer {{ display: none !important; }}

/* ── Minimalist AI-Agent Sidebar ── */
[data-testid="stSidebar"] {{
    background-color: {T['sidebar_bg']} !important;
    border-right: 1px solid {T['border']} !important;
    min-width: 210px !important;
    max-width: 210px !important;
    width: 210px !important;
}}
[data-testid="stSidebarUserContent"] {{
    padding: 14px 12px 16px 12px !important;
}}
[data-testid="stSidebarUserContent"] > div > [data-testid="stVerticalBlock"] {{
    min-height: calc(100vh - 76px) !important;
    display: flex !important;
    flex-direction: column !important;
    gap: 4px !important;
}}
.sidebar-brand {{
    display: flex; align-items: center; justify-content: space-between;
    padding: 6px 10px 14px 10px;
    margin-bottom: 8px;
    border-bottom: 1px solid {T['border']};
}}
.sidebar-brand-text {{
    font-family: 'Space Grotesk', sans-serif !important;
    font-size: 16px; font-weight: 700; letter-spacing: -0.02em;
    color: {T['text']};
}}
.sidebar-brand-badge {{
    font-family: 'JetBrains Mono', monospace !important;
    font-size: 10px; font-weight: 600; letter-spacing: 0.05em; text-transform: uppercase;
    padding: 2px 7px; border-radius: 9999px;
    background: {T['pill_bg']}; color: {T['pill_text']}; border: 1px solid {T['pill_border']};
}}
.stSidebar button {{
    border: 1px solid transparent !important; background: transparent !important;
    color: {T['text_dim']} !important; padding: 8px 12px !important;
    border-radius: 10px !important; font-size: 13px !important;
    font-weight: 500 !important; width: 100% !important;
    display: flex !important; align-items: center !important; justify-content: flex-start !important;
    box-shadow: none !important; line-height: 1.3 !important;
    transition: background 0.15s ease, color 0.15s ease !important;
}}
.stSidebar button:hover {{
    background: {T['surface_hover']} !important; color: {T['text']} !important;
}}
.stSidebar .nav-active button {{
    background: {T['surface_hover']} !important;
    border-color: {T['border']} !important;
    color: {T['text']} !important;
    font-weight: 600 !important;
}}
[data-testid="stVerticalBlock"] > [data-testid="stElementContainer"]:has(.sidebar-footer-push) {{
    margin-top: auto !important;
    padding-top: 12px !important;
    border-top: 1px solid {T['border']} !important;
}}
.sidebar-profile-card {{
    display: flex; align-items: center; gap: 10px;
    padding: 10px 10px; margin-top: 6px;
    border-radius: 10px; background: {T['surface']}; border: 1px solid {T['border']};
}}
.sidebar-avatar {{
    width: 30px; height: 30px; border-radius: 8px; flex-shrink: 0;
    background: {T['accent']}; color: {T['accent_text']};
    display: flex; align-items: center; justify-content: center;
    font-size: 12px; font-weight: 700; position: relative;
}}
.sidebar-avatar-dot {{
    position: absolute; bottom: -2px; right: -2px;
    width: 9px; height: 9px; border-radius: 50%;
    background: #10B981; border: 2px solid {T['sidebar_bg']};
}}
.sidebar-profile-meta {{
    display: flex; flex-direction: column; min-width: 0;
}}
.sidebar-profile-name {{
    font-size: 12.5px; font-weight: 600; color: {T['text']}; line-height: 1.2;
}}
.sidebar-profile-sub {{
    font-size: 10.5px; color: {T['text_faint']}; line-height: 1.2; margin-top: 2px;
}}

/* ── Top Header Utility Bar ── */
.status-pill {{
    display: inline-flex; align-items: center; gap: 8px;
    padding: 5px 13px; border-radius: 9999px;
    background: {T['surface']}; border: 1px solid {T['border']};
    font-size: 12px; color: {T['text_dim']};
}}
.status-dot {{ width: 7px; height: 7px; border-radius: 50%; background: #10B981; }}
.st-key-theme_btn {{
    display: flex !important; justify-content: flex-end !important;
}}
.st-key-theme_btn button {{
    border-radius: 9999px !important; padding: 5px 14px !important;
    font-size: 12px !important; font-weight: 500 !important;
    border: 1px solid {T['border']} !important;
    background: {T['surface']} !important; color: {T['text_dim']} !important;
    width: auto !important; min-height: unset !important;
}}
.st-key-theme_btn button:hover {{
    background: {T['surface_hover']} !important; color: {T['text']} !important;
}}

/* ── Hero Landing ── */
.hero-wrapper {{ text-align: center; margin-top: 84px; margin-bottom: 26px; }}
.hero-brand-name {{ font-size: 56px; font-weight: 700; color: {T['text']}; letter-spacing: -0.04em; line-height: 1; }}
.hero-sub {{ font-size: 15px; color: {T['text_dim']}; margin-top: 12px; font-weight: 400; }}
.console-container {{ max-width: 680px; margin: 0 auto 24px; padding: 0; }}

/* ── Chat Input ── */
[data-testid="stBottomBlockContainer"] {{
    background: transparent !important;
}}
[data-testid="stChatInput"] {{ max-width: 872px !important; margin: 0 auto !important; padding: 0 !important; }}
[data-testid="stChatInput"] > div {{
    border-radius: 20px !important; border: 1px solid {T['border']} !important;
    background: {T['input_bg']} !important;
    box-shadow: 0 8px 24px -6px rgba(0,0,0,0.22) !important;
    padding: 12px 16px !important; min-height: 62px !important;
}}
[data-testid="stChatInput"] textarea {{ font-size: 14.5px !important; color: {T['text']} !important; background: transparent !important; }}
[data-testid="stChatInput"] textarea::placeholder {{ color: {T['text_faint']} !important; }}
[data-testid="stChatInput"] button {{
    border-radius: 50% !important; background-color: {T['accent']} !important;
    color: {T['accent_text']} !important; width: 36px !important; height: 36px !important; border: none !important;
}}

/* ── Popover & File Uploader Clean Styling ── */
[data-testid="stPopover"] > div > button {{
    border-radius: 9999px !important; border: 1px solid {T['border']} !important;
    background: {T['surface']} !important; color: {T['text_dim']} !important;
    font-size: 12px !important; font-weight: 500 !important; padding: 6px 14px !important;
    white-space: nowrap !important; width: 100% !important;
}}
[data-testid="stPopover"] > div > button:hover {{
    background: {T['surface_hover']} !important; color: {T['text']} !important;
}}
[data-testid="stFileUploaderDropzone"] {{
    border-radius: 12px !important; border: 1px dashed {T['border']} !important;
    background: {T['surface']} !important; padding: 14px !important;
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

.stButton > button {{
    border-radius: 9999px !important; border: 1px solid {T['border']} !important;
    background: {T['surface']} !important; color: {T['text_dim']} !important;
    font-size: 12px !important; font-weight: 500 !important; padding: 6px 14px !important;
    box-shadow: 0 1px 2px rgba(0,0,0,0.02) !important;
    white-space: nowrap !important;
}}
.stButton > button:hover {{ background: {T['surface_hover']} !important; color: {T['text']} !important; }}

[data-testid="stVerticalBlockBorderWrapper"]:has(.toolbar-marker),
[data-testid="stLayoutWrapper"]:has(.toolbar-marker) > div {{
    background: {T['surface']} !important;
    border-color: {T['border']} !important;
    border-radius: 14px !important;
    padding: 8px 12px !important;
    margin: 6px 0 18px 0 !important;
}}
[data-testid="stElementContainer"]:has(.toolbar-marker) {{
    display: none !important;
}}
.active-doc-pill {{
    display: inline-flex; align-items: center; gap: 7px;
    padding: 5px 12px; border-radius: 9999px;
    background: {T['surface_hover']}; border: 1px solid {T['border']};
    font-family: 'JetBrains Mono', monospace !important;
    font-size: 11.5px; color: {T['text']}; font-weight: 500;
    max-width: 100%; overflow: hidden; text-overflow: ellipsis; white-space: nowrap;
}}
.active-doc-dot {{ width: 6px; height: 6px; border-radius: 50%; background: #10B981; flex-shrink: 0; }}

.chat-wrap {{ padding: 4px 0 72px; }}
.msg-user {{ display: flex; justify-content: flex-end; margin-bottom: 18px; }}
.msg-ai   {{ display: flex; justify-content: flex-start; margin-bottom: 16px; gap: 12px; }}
.bubble-user {{
    background: {T['bubble_user_bg']}; color: {T['bubble_user_text']};
    padding: 12px 18px; border-radius: 16px; font-size: 14px;
    line-height: 1.6; max-width: 78%; box-shadow: 0 2px 8px rgba(0,0,0,0.08);
}}
.ai-card-header {{
    display: flex; align-items: center; justify-content: space-between;
    flex-wrap: wrap; gap: 8px; padding-bottom: 10px; margin-bottom: 12px;
    border-bottom: 1px solid {T['border']};
}}
.ai-card-title {{
    display: inline-flex; align-items: center; gap: 8px;
    font-size: 13px; font-weight: 600; color: {T['text']}; letter-spacing: -0.01em;
}}
.ai-mode-pill {{
    display: inline-flex; align-items: center; gap: 5px;
    padding: 2px 9px; border-radius: 9999px;
    background: {T['pill_bg']}; color: {T['pill_text']}; border: 1px solid {T['pill_border']};
    font-family: 'JetBrains Mono', monospace !important;
    font-size: 10.5px; font-weight: 600; letter-spacing: 0.03em; text-transform: uppercase;
}}
.ai-meta-right {{
    display: inline-flex; align-items: center; gap: 10px;
    font-family: 'JetBrains Mono', monospace !important;
    font-size: 11px; color: {T['text_faint']}; font-variant-numeric: tabular-nums;
}}
.kpi-strip {{
    display: grid; grid-template-columns: repeat(auto-fit, minmax(155px, 1fr));
    gap: 10px; margin: 12px 0 18px 0;
}}
.kpi-chip {{
    background: {T['kpi_bg']}; border: 1px solid {T['border']};
    border-top: 2px solid {T['callout_border']};
    border-radius: 10px; padding: 11px 13px;
}}
.kpi-label {{
    font-size: 11px; color: {T['text_dim']}; font-weight: 500;
    white-space: nowrap; overflow: hidden; text-overflow: ellipsis;
}}
.kpi-val {{
    font-family: 'JetBrains Mono', monospace !important;
    font-variant-numeric: tabular-nums;
    font-size: 19px; color: {T['text']}; font-weight: 700;
    margin-top: 3px; letter-spacing: -0.02em;
}}
.cite-pill {{
    display: inline-flex; align-items: center; gap: 4px;
    padding: 1px 8px; border-radius: 9999px;
    background: {T['pill_bg']}; color: {T['pill_text']}; border: 1px solid {T['pill_border']};
    font-family: 'JetBrains Mono', monospace !important;
    font-size: 11px; font-weight: 600; margin: 0 2px; vertical-align: baseline;
}}
.visual-badge-hdr {{
    display: inline-flex; align-items: center; gap: 6px;
    padding: 3px 9px; border-radius: 6px; margin-bottom: 6px;
    background: {T['surface_hover']}; border: 1px solid {T['border']};
    font-family: 'JetBrains Mono', monospace !important;
    font-size: 10.5px; font-weight: 600; color: {T['text_dim']}; letter-spacing: 0.03em;
}}
/* Editorial Key Takeaway Box */
.takeaway-box {{
    background: {T['callout_bg']};
    border: 1px solid {T['border']};
    border-left: 4px solid {T['callout_border']};
    border-radius: 0 12px 12px 0;
    padding: 14px 18px;
    margin: 8px 0 18px 0;
}}
.takeaway-eyebrow {{
    font-family: 'JetBrains Mono', monospace !important;
    font-size: 10.5px; font-weight: 700; letter-spacing: 0.08em;
    text-transform: uppercase; color: {T['callout_border']};
    margin-bottom: 5px;
}}
.takeaway-body {{
    font-family: 'Source Serif 4', Georgia, serif !important;
    font-size: 16.5px; line-height: 1.62; color: {T['text']};
}}
/* Rich AI response container card (works across all Streamlit container testids) */
[data-testid="stVerticalBlockBorderWrapper"]:has(.ai-card-header),
[data-testid="stLayoutWrapper"]:has(.ai-card-header) > div,
[data-testid="stVerticalBlock"]:has(.ai-card-header) {{
    border-color: {T['border']} !important;
}}
[data-testid="stMain"] [data-testid="stMarkdownContainer"] {{
    font-family: 'Plus Jakarta Sans', sans-serif !important;
    font-size: 15px !important; line-height: 1.76 !important; color: {T['body_text']} !important;
}}
[data-testid="stMain"] [data-testid="stMarkdownContainer"] strong {{
    color: {T['text']} !important; font-weight: 600 !important;
}}
[data-testid="stMain"] [data-testid="stMarkdownContainer"] h1,
[data-testid="stMain"] [data-testid="stMarkdownContainer"] h2,
[data-testid="stMain"] [data-testid="stMarkdownContainer"] h3 {{
    font-family: 'Space Grotesk', sans-serif !important;
    font-size: 1.24rem !important; font-weight: 700 !important;
    margin: 22px 0 10px 0 !important; color: {T['text']} !important; letter-spacing: -0.02em !important;
    border-left: 3px solid {T['callout_border']} !important; padding-left: 11px !important;
    padding-bottom: 5px !important; border-bottom: 1px solid {T['border']} !important;
}}
[data-testid="stMain"] [data-testid="stMarkdownContainer"] h4 {{
    font-family: 'Space Grotesk', sans-serif !important;
    font-size: 1.04rem !important; font-weight: 600 !important;
    margin: 14px 0 6px 0 !important; color: {T['callout_border']} !important;
    letter-spacing: -0.01em !important;
}}
[data-testid="stMain"] [data-testid="stMarkdownContainer"] li {{
    margin-bottom: 7px !important;
}}
[data-testid="stMain"] [data-testid="stMarkdownContainer"] ul li::marker {{
    color: {T['callout_border']} !important;
}}
[data-testid="stMain"] [data-testid="stMarkdownContainer"] ol li::marker {{
    font-family: 'JetBrains Mono', monospace !important;
    font-weight: 700 !important; color: {T['callout_border']} !important;
}}
[data-testid="stMain"] [data-testid="stMarkdownContainer"] blockquote {{
    background: {T['callout_bg']} !important;
    border-left: 4px solid {T['callout_border']} !important;
    border-radius: 0 12px 12px 0 !important;
    padding: 14px 18px !important; margin: 10px 0 18px 0 !important;
    font-family: 'Source Serif 4', Georgia, serif !important;
    color: {T['text']} !important; font-size: 16.5px !important; line-height: 1.62 !important;
}}
[data-testid="stMain"] [data-testid="stMarkdownContainer"] blockquote strong {{
    font-family: 'JetBrains Mono', monospace !important; font-size: 11px !important;
    letter-spacing: 0.08em !important; text-transform: uppercase !important;
    color: {T['callout_border']} !important; display: block !important; margin-bottom: 4px !important;
}}
[data-testid="stMain"] [data-testid="stMarkdownContainer"] table {{
    width: 100% !important; border-collapse: separate !important; border-spacing: 0 !important;
    border: 1px solid {T['border']} !important; border-radius: 10px !important;
    overflow: hidden !important; margin: 14px 0 20px 0 !important; font-size: 13.5px !important;
    font-variant-numeric: tabular-nums !important;
}}
[data-testid="stMain"] [data-testid="stMarkdownContainer"] thead th {{
    background: {T['table_head_bg']} !important; color: {T['text']} !important;
    font-family: 'Space Grotesk', sans-serif !important;
    font-size: 11.5px !important; font-weight: 700 !important; text-transform: uppercase !important;
    letter-spacing: 0.06em !important; padding: 12px 14px !important;
    border-bottom: 1px solid {T['border']} !important; text-align: left !important;
}}
[data-testid="stMain"] [data-testid="stMarkdownContainer"] tbody td {{
    padding: 11px 14px !important; border-bottom: 1px solid {T['border']} !important;
    vertical-align: top !important; line-height: 1.58 !important; color: {T['body_text']} !important;
}}
[data-testid="stMain"] [data-testid="stMarkdownContainer"] tbody td:first-child {{
    font-family: 'Space Grotesk', sans-serif !important; font-weight: 600 !important; color: {T['text']} !important;
}}
[data-testid="stMain"] [data-testid="stMarkdownContainer"] tbody tr:nth-child(even) {{
    background: {T['table_stripe']} !important;
}}
[data-testid="stMain"] [data-testid="stMarkdownContainer"] tbody tr:hover {{
    background: {T['surface_hover']} !important;
}}
[data-testid="stMain"] [data-testid="stMarkdownContainer"] tbody tr:last-child td {{
    border-bottom: none !important;
}}
[data-testid="stMain"] [data-testid="stMarkdownContainer"] code {{
    font-family: 'JetBrains Mono', monospace !important;
    background: {T['code_bg']} !important; padding: 2px 7px !important;
    border-radius: 6px !important; font-size: 12.5px !important; color: {T['pill_text']} !important;
}}
.msg-meta {{
    font-size: 11px; color: {T['text_faint']};
    margin-top: 6px; display: flex; align-items: center; gap: 8px;
}}
.source-badge {{
    display: inline-flex; align-items: center; gap: 5px; padding: 3px 8px;
    border-radius: 6px; background: {T['surface_hover']}; border: 1px solid {T['border']};
    font-size: 11px; color: {T['text_dim']};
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
.stSidebar .st-key-nav_{st.session_state.view} button {{
    background: {T['surface_hover']} !important;
    border-color: {T['border']} !important;
    color: {T['text']} !important;
    font-weight: 600 !important;
}}
</style>
""", unsafe_allow_html=True)

# ── Icons ─────────────────────────────────────────────────────────────────
ICON_DOC = '<svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M14.5 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V7.5L14.5 2z"/><polyline points="14 2 14 8 20 8"/></svg>'
ICON_AI = '<svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M12 2l2.2 6.8L21 11l-6.8 2.2L12 20l-2.2-6.8L3 11l6.8-2.2z"/></svg>'
ICON_EYE = '<svg width="12" height="12" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M1 12s4-8 11-8 11 8 11 8-4 8-11 8-11-8-11-8z"/><circle cx="12" cy="12" r="3"/></svg>'
ICON_BOLT = '<svg width="12" height="12" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><polygon points="13 2 3 14 12 14 11 22 21 10 12 10 13 2"/></svg>'
ICON_CLOCK = '<svg width="11" height="11" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><circle cx="12" cy="12" r="10"/><polyline points="12 6 12 12 16 14"/></svg>'
ICON_CHART = '<svg width="12" height="12" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><line x1="18" y1="20" x2="18" y2="10"/><line x1="12" y1="20" x2="12" y2="4"/><line x1="6" y1="20" x2="6" y2="14"/></svg>'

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
    st.markdown(
        '<div class="sidebar-brand"><span class="sidebar-brand-text">RAGitus</span>'
        '<span class="sidebar-brand-badge">Agent</span></div>',
        unsafe_allow_html=True,
    )
    for key, label in SIDEBAR_ITEMS:
        if st.button(label, use_container_width=True, key=f"nav_{key}"):
            set_view(key)
            st.rerun()

    st.markdown('<div class="sidebar-footer-push"></div>', unsafe_allow_html=True)
    if st.button("Help", use_container_width=True, key="nav_help"):
        set_view("help")
        st.rerun()
    st.markdown(
        '<div class="sidebar-profile-card">'
        '<div class="sidebar-avatar">A<div class="sidebar-avatar-dot"></div></div>'
        '<div class="sidebar-profile-meta">'
        '<div class="sidebar-profile-name">Aditya</div>'
        '<div class="sidebar-profile-sub">Workspace</div>'
        '</div></div>',
        unsafe_allow_html=True,
    )

# ── Header ────────────────────────────────────────────────────────────────
status_text = "All systems operational" if api_online else "Backend unreachable"
status_color = "#10B981" if api_online else "#EF4444"

top_l, top_r = st.columns([5, 1.4], vertical_alignment="center")
with top_l:
    st.markdown(
        f'<div class="status-pill"><div class="status-dot" style="background:{status_color};"></div>'
        f'<span>System status: <span style="color:{status_color};font-weight:500;">{status_text}</span></span></div>',
        unsafe_allow_html=True,
    )
with top_r:
    theme_lbl = "Light mode" if st.session_state.dark_mode else "Dark mode"
    if st.button(theme_lbl, key="theme_btn", help="Switch light/dark appearance"):
        toggle_theme()
        st.rerun()

# ── Custom progress bar helper ────────────────────────────────────────────
progress_placeholder = st.empty()

def render_progress(pct: int, label: str, target_ph=None):
    ph = target_ph if target_ph is not None else progress_placeholder
    safe_label = _html.escape(str(label))
    ph.markdown(f"""
    <div class="progress-wrap">
      <div class="progress-label">
        <span>{safe_label}</span>
        <span class="progress-pct">{pct}%</span>
      </div>
      <div class="progress-track">
        <div class="progress-fill" style="width:{pct}%;"></div>
      </div>
    </div>""", unsafe_allow_html=True)

def stream_upload(uploaded_file, on_event=None):
    """Upload any supported document to the API and return (ok, collection_name, error_msg)."""
    uploaded_file.seek(0)
    upload_ok = False
    collection_name = None
    error_msg = None
    mime_type = getattr(uploaded_file, "type", None) or "application/octet-stream"
    try:
        with requests.post(
            f"{API}/upload",
            files={"file": (uploaded_file.name, uploaded_file, mime_type)},
            stream=True,
            timeout=3600,
        ) as r:
            r.encoding = "utf-8"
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
            del_r = requests.delete(
                f"{API}/document/{selected_doc}",
                headers={"X-Admin-Token": st.session_state.admin_token},
                timeout=10,
            )
            if del_r.status_code == 403:
                st.session_state.need_admin_token = True
            else:
                st.session_state.need_admin_token = False
                st.session_state.active_doc = None
                st.rerun()

        if st.session_state.get("need_admin_token"):
            st.warning("Deletion is admin-protected on this deployment. Enter Admin Token to delete:")
            tok = st.text_input("Admin Token", type="password", key="admin_token_input")
            if tok:
                st.session_state.admin_token = tok

        try:
            vis_res = requests.get(f"{API}/visuals/{selected_doc}", timeout=5)
            vis_items = vis_res.json().get("visuals", []) if vis_res.ok else []
        except requests.exceptions.RequestException:
            vis_items = []
        if vis_items:
            with st.expander(f"Extracted Charts, Diagrams & Figures ({len(vis_items)})", expanded=False):
                cols = st.columns(min(3, len(vis_items)))
                for idx, v in enumerate(vis_items):
                    with cols[idx % len(cols)]:
                        try:
                            img_r = requests.get(f"{API}/visual/{selected_doc}/{v['filename']}", timeout=5)
                            if img_r.ok:
                                st.image(img_r.content, caption=v["filename"], use_container_width=True)
                        except requests.exceptions.RequestException:
                            pass
    else:
        st.markdown(f'<p style="color:{T["text_dim"]};">No documents indexed yet. Upload a file from the chat view.</p>', unsafe_allow_html=True)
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

    _CITE_RE = re.compile(
        r"(\[(?:Fig(?:ure)?\.?\s*\d+[^\]\n]{0,40}|Source\s*\d+[^\]\n]{0,30}|Page\s*\d+[^\]\n]{0,20})\]"
        r"|\((?:Page\s*\d+|Fig(?:ure)?\.?\s*\d+[^\)\n]{0,25})\))",
        re.IGNORECASE,
    )

    _EMOJI_STRIP_RE = re.compile(
        r"[\U0001F300-\U0001FAFF\u2600-\u27BF]|[\d#*]\ufe0f?\u20e3",
    )

    def _beautify_markdown(text: str) -> str:
        """Normalize heading scale, strip decorative emojis, clean table cells, and style citation pills."""
        if not text:
            return ""
        text = _EMOJI_STRIP_RE.sub("", text)
        segments = re.split(r"(```[\s\S]*?```)", text)
        out = []
        for idx, seg in enumerate(segments):
            if idx % 2 == 1:
                out.append(seg)
                continue
            lines = []
            for ln in seg.splitlines():
                if re.match(r"^\s*#\s+", ln):
                    ln = re.sub(r"^\s*#\s+", "### ", ln)
                elif re.match(r"^\s*##\s+", ln):
                    ln = re.sub(r"^\s*##\s+", "#### ", ln)
                elif ln.lstrip().startswith("|") and not re.match(r"^\s*\|?[\s:\-|]+\|?\s*$", ln):
                    ln = re.sub(r"\|\s*-\s+", "| • ", ln)
                lines.append(ln)
            cleaned = "\n".join(lines)
            cleaned = _CITE_RE.sub(
                lambda m: f'<span class="cite-pill">{ICON_DOC} {_html.escape(m.group(0).strip("[]()"))}</span>',
                cleaned,
            )
            out.append(cleaned)
        return "".join(out)

    def _extract_kpi_chips(text: str, tables: list[pd.DataFrame] | None = None) -> list[tuple[str, str]]:
        """Pull concise numeric KPI highlights from bold key-value lines or Markdown tables."""
        if not text:
            return []
        chips: list[tuple[str, str]] = []
        seen_labels = set()
        pattern = re.compile(
            r"(?:^|\n)\s*(?:[-•*]|\d+\.)?\s*\*\*([^*:\n]{2,30})\*\*\s*:\s*([^\n;|]{2,26})",
        )
        for match in pattern.finditer(text):
            label = match.group(1).strip()
            raw_val = re.sub(r"\*+|`", "", match.group(2)).strip()
            if not re.search(r"\d", raw_val) or len(raw_val) > 22:
                continue
            val_short = re.split(r"[.(,]\s+[a-zA-Z]{3,}", raw_val)[0].strip()
            if len(val_short) > 20 or label.lower() in seen_labels:
                continue
            seen_labels.add(label.lower())
            chips.append((label, val_short))
            if len(chips) >= 4:
                return chips

        # Pull crisp comparison metrics from Markdown tables or prose numbers when bullet KPIs aren't present.
        _NUM_TOKEN_RE = re.compile(r"(?:[$€£]?\d[\d,]*(?:\.\d+)?\s*(?:%|×|x|ms|s|K|M|B)\b)")
        for df in (tables or []):
            if df.shape[1] < 2:
                continue
            cols = list(df.columns)
            for _, row in df.iterrows():
                row_lbl = re.sub(r"\s*\([^)]*\)", "", str(row[cols[0]])).strip()
                if len(row_lbl) > 28:
                    row_lbl = row_lbl[:25] + "..."
                for col_name in cols[1:]:
                    val = str(row[col_name]).strip()
                    if not val or val in ("-", "–", "—", "N/A"):
                        continue
                    # Extract short standalone value or crisp highlighted metric inside descriptive cell.
                    m = _NUM_TOKEN_RE.search(val)
                    short_val = val if (re.search(r"\d", val) and len(val) <= 18) else (m.group(0) if m else "")
                    if not short_val:
                        continue
                    col_short = re.sub(r"\s*\([^)]*\)", "", str(col_name)).strip()
                    chip_lbl = row_lbl if col_short.lower() in ("description", "value", "details", "notes") else f"{col_short} · {row_lbl}"
                    if chip_lbl.lower() in seen_labels:
                        continue
                    seen_labels.add(chip_lbl.lower())
                    chips.append((chip_lbl, short_val))
                    if len(chips) >= 4:
                        return chips

        return chips if len(chips) >= 2 else []

    def _extract_markdown_tables(text: str) -> list[pd.DataFrame]:
        """Parse Markdown pipe tables cleanly into DataFrames for interactive exploration."""
        if not text or "|" not in text:
            return []
        tables: list[pd.DataFrame] = []
        lines = text.splitlines()
        i = 0
        while i + 1 < len(lines):
            if "|" in lines[i] and re.match(r"^\s*\|?[\s:\-|]+\|?\s*$", lines[i + 1]) and "-" in lines[i + 1]:
                block = [lines[i]]
                j = i + 2
                while j < len(lines) and "|" in lines[j] and lines[j].strip():
                    block.append(lines[j])
                    j += 1
                def _split_md(row: str) -> list[str]:
                    cells = [re.sub(r"\*+|`|<[^>]+>", "", c).strip() for c in row.split("|")]
                    if cells and cells[0] == "":
                        cells = cells[1:]
                    if cells and cells[-1] == "":
                        cells = cells[:-1]
                    return cells
                headers = _split_md(block[0])
                seen_cols = {}
                uniq_headers = []
                for h in headers:
                    cnt = seen_cols.get(h, 0) + 1
                    seen_cols[h] = cnt
                    uniq_headers.append(h if cnt == 1 else f"{h} ({cnt})")
                rows = [_split_md(r) for r in block[1:]]
                valid_rows = [r for r in rows if len(r) == len(uniq_headers)]
                if uniq_headers and valid_rows:
                    tables.append(pd.DataFrame(valid_rows, columns=uniq_headers))
                i = j
            else:
                i += 1
        return tables

    def render_visual_proofs(visuals):
        if not visuals:
            return
        with st.expander(f"Referenced Charts, Diagrams & Figures ({len(visuals)})", expanded=True):
            cols = st.columns(min(2, len(visuals)))
            for idx, v in enumerate(visuals):
                col_name = v.get("collection") or selected_doc
                fname = v.get("filename")
                if not col_name or not fname:
                    continue
                vtype = str(v.get("visual_type") or "figure").upper()
                fig_lbl = v.get("figure_label") or fname
                page_no = v.get("page", "?")
                title_txt = v.get("title") or ""
                with cols[idx % len(cols)]:
                    st.markdown(
                        f'<div class="visual-badge-hdr">{ICON_CHART} {_html.escape(vtype)} · {_html.escape(str(fig_lbl))} · Page {_html.escape(str(page_no))}</div>',
                        unsafe_allow_html=True,
                    )
                    try:
                        img_r = requests.get(f"{API}/visual/{col_name}/{fname}", timeout=5)
                        if img_r.ok:
                            st.image(img_r.content, caption=title_txt or None, use_container_width=True)
                    except requests.exceptions.RequestException:
                        pass

    def render_ai_message(msg: dict, msg_idx: int, doc_name: str):
        content = msg.get("content", "")
        ts_str = format_time(msg.get("ts", _time.time()))
        visuals = msg.get("visuals") or []
        elapsed = msg.get("elapsed")
        mode_html = (
            f'{ICON_EYE} Visual VLM + Hybrid' if visuals else f'{ICON_BOLT} Hybrid RAG'
        )
        speed_html = (
            f'<span style="display:inline-flex;align-items:center;gap:4px;">{ICON_CLOCK} {elapsed:.1f}s</span>'
            if isinstance(elapsed, (int, float))
            else ""
        )

        with st.container(border=True):
            st.markdown(
                f"""
                <div class="ai-card-header">
                  <div class="ai-card-title">
                    <div class="ai-avatar" style="width:24px;height:24px;margin-top:0;">{ICON_AI}</div>
                    <span>RAGitus</span>
                    <span class="ai-mode-pill">{mode_html}</span>
                  </div>
                  <div class="ai-meta-right">
                    {speed_html}
                    <span>{ts_str}</span>
                    <span class="source-badge">{ICON_DOC} {_html.escape(doc_name or 'Document')}</span>
                  </div>
                </div>""",
                unsafe_allow_html=True,
            )

            tables = _extract_markdown_tables(content)
            kpis = _extract_kpi_chips(content, tables=tables)
            if kpis:
                chips_html = "".join(
                    f'<div class="kpi-chip"><div class="kpi-label">{_html.escape(lbl)}</div>'
                    f'<div class="kpi-val">{_html.escape(val)}</div></div>'
                    for lbl, val in kpis
                )
                st.markdown(f'<div class="kpi-strip">{chips_html}</div>', unsafe_allow_html=True)

            # Render leading Key Takeaway blockquote explicitly as a Source Serif 4 editorial callout card.
            render_content = content
            tk_match = re.match(r"^\s*>\s*\*\*Key Takeaway:\*\*\s*(.+?)(?:\n\s*\n|\n(?!>)|\Z)", content, re.DOTALL | re.IGNORECASE)
            if tk_match:
                tk_text = re.sub(r"\n>\s*", " ", tk_match.group(1)).strip()
                tk_text = re.sub(r"\*\*([^*]+)\*\*", r"<strong>\1</strong>", _html.escape(tk_text))
                st.markdown(
                    f'<div class="takeaway-box"><div class="takeaway-eyebrow">KEY TAKEAWAY</div><div class="takeaway-body">{tk_text}</div></div>',
                    unsafe_allow_html=True,
                )
                render_content = content[tk_match.end():].lstrip()

            st.markdown(_beautify_markdown(render_content), unsafe_allow_html=True)

            if tables:
                c_tbl, c_cpy, _ = st.columns([2, 1.5, 2.5])
                with c_tbl:
                    for t_idx, df in enumerate(tables):
                        lbl = f"Interactive Table ({len(df)} rows)" if len(tables) == 1 else f"Table {t_idx + 1} ({len(df)} rows)"
                        with st.expander(lbl, expanded=False):
                            st.dataframe(df, use_container_width=True, hide_index=True)
                            st.download_button(
                                "Download CSV",
                                data=df.to_csv(index=False).encode("utf-8"),
                                file_name=f"ragitus_table_{msg_idx}_{t_idx}.csv",
                                mime="text/csv",
                                key=f"csv_{msg_idx}_{t_idx}",
                            )
                with c_cpy:
                    with st.expander("Copy Markdown", expanded=False):
                        st.code(content, language="markdown")
            elif content:
                c_cpy, _ = st.columns([1.6, 4.4])
                with c_cpy:
                    with st.expander("Copy Markdown", expanded=False):
                        st.code(content, language="markdown")

        render_visual_proofs(visuals)

    def _run_ingest_ui(file_obj):
        prog_ph = st.empty()
        status_ph = st.empty()
        current_pct = [2]
        render_progress(2, "Uploading document & starting parser...", target_ph=prog_ph)

        base_map = {"parsing": 2, "visuals": 18, "chunking": 45, "embedding": 52, "tables": 85, "indexing": 93}
        span_map = {"parsing": 0.16, "visuals": 0.27, "chunking": 0.07, "embedding": 0.33, "tables": 0.08, "indexing": 0.06}

        def handle_event(data):
            stage = data.get("stage", "")
            pct = data.get("pct", 0)
            msg = data.get("msg", "")
            if stage == "done":
                current_pct[0] = 100
                render_progress(100, f"Done — {msg}", target_ph=prog_ph)
            elif stage in base_map:
                nxt = max(current_pct[0], min(100, base_map[stage] + int(pct * span_map[stage])))
                current_pct[0] = nxt
                render_progress(nxt, f"{stage.title()} — {msg}", target_ph=prog_ph)

        ok, collection_name, error_msg = stream_upload(file_obj, on_event=handle_event)
        if ok:
            if collection_name:
                st.session_state.active_doc = collection_name
            status_ph.success("Ready")
            st.rerun()
        else:
            prog_ph.empty()
            status_ph.error(f"Upload failed: {error_msg}")

    def run_query(user_query, doc_for_query):
        st.markdown(
            f'<div class="msg-user"><div class="bubble-user">{_html.escape(user_query)}</div></div>',
            unsafe_allow_html=True,
        )

        if not doc_for_query:
            st.session_state.messages.append({"role": "user", "content": user_query, "ts": _time.time()})
            st.session_state.messages.append({"role": "assistant", "content": "No document is indexed yet. Upload a file first.", "ts": _time.time()})
            st.rerun()
            return

        thinking_ph = st.empty()
        thinking_ph.markdown(f'<div class="msg-ai"><div class="ai-avatar">{ICON_AI}</div><div class="typing-bubble"><span class="typing-dot"></span><span class="typing-dot"></span><span class="typing-dot"></span></div></div>', unsafe_allow_html=True)

        answer_text = ""
        visual_sources = []
        stream_ph = None
        t_start = _time.perf_counter()
        last_paint = 0.0
        try:
            with requests.post(
                f"{API}/ask",
                json={
                    "question": user_query,
                    "collection": doc_for_query,
                    "session_id": st.session_state.session_id,
                },
                stream=True,
                timeout=(10, 180),
            ) as r:
                r.encoding = "utf-8"
                raw_vis = r.headers.get("X-RAGitus-Visuals")
                if raw_vis:
                    try:
                        visual_sources = json.loads(raw_vis)
                    except json.JSONDecodeError:
                        visual_sources = []
                if not r.ok:
                    answer_text = f"Request failed ({r.status_code})"
                    thinking_ph.empty()
                else:
                    for chunk in r.iter_content(chunk_size=None, decode_unicode=True):
                        if not chunk:
                            continue
                        if stream_ph is None:
                            thinking_ph.empty()
                            mode_lbl = f"{ICON_EYE} Visual VLM + Hybrid" if visual_sources else f"{ICON_BOLT} Hybrid RAG"
                            live_box = st.container(border=True)
                            with live_box:
                                st.markdown(
                                    f"""
                                    <div class="ai-card-header">
                                      <div class="ai-card-title">
                                        <div class="ai-avatar" style="width:24px;height:24px;margin-top:0;">{ICON_AI}</div>
                                        <span>RAGitus</span>
                                        <span class="ai-mode-pill">{mode_lbl}</span>
                                      </div>
                                      <div class="ai-meta-right"><span>Streaming…</span></div>
                                    </div>""",
                                    unsafe_allow_html=True,
                                )
                                stream_ph = st.empty()
                        answer_text += chunk
                        now = _time.perf_counter()
                        if now - last_paint >= 0.04:
                            stream_ph.markdown(_beautify_markdown(answer_text) + " ▌", unsafe_allow_html=True)
                            last_paint = now
        except requests.exceptions.RequestException as e:
            thinking_ph.empty()
            answer_text = f"Connection error: {e}"

        if stream_ph is not None and answer_text:
            stream_ph.markdown(_beautify_markdown(answer_text), unsafe_allow_html=True)

        elapsed = round(_time.perf_counter() - t_start, 2)
        ts = _time.time()
        st.session_state.messages.append({"role": "user", "content": user_query, "ts": ts})
        st.session_state.messages.append({
            "role": "assistant",
            "content": answer_text or "No response.",
            "ts": ts,
            "visuals": visual_sources,
            "elapsed": elapsed,
        })
        st.rerun()

    def _render_doc_selector_or_pill(doc_list, active_doc_name, key_suffix):
        if len(doc_list) > 1:
            idx = doc_list.index(active_doc_name) if active_doc_name in doc_list else 0
            picked = st.selectbox(
                "Document",
                doc_list,
                index=idx,
                format_func=lambda d: d.replace("_", " "),
                label_visibility="collapsed",
                key=f"doc_switcher_{key_suffix}",
            )
            if picked != st.session_state.active_doc:
                st.session_state.active_doc = picked
                st.rerun()
        elif active_doc_name:
            doc_disp = _html.escape(active_doc_name.replace("_", " "))
            st.markdown(
                f'<div class="active-doc-pill"><div class="active-doc-dot"></div>{ICON_DOC} {doc_disp}</div>',
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                '<div class="active-doc-pill"><span style="opacity:0.7;">No document loaded</span></div>',
                unsafe_allow_html=True,
            )

    # ── Landing (no messages) ──
    if not st.session_state.messages:
        st.markdown(
            '<div class="hero-wrapper">'
            '<div class="hero-brand-name">RAGitus</div>'
            '<div class="hero-sub">Precision context. Unbounded answers.</div>'
            '</div>',
            unsafe_allow_html=True,
        )

        st.markdown('<div class="console-container">', unsafe_allow_html=True)
        ingest_landing = False
        uploaded = None
        with st.container(border=True):
            st.markdown('<span class="toolbar-marker"></span>', unsafe_allow_html=True)
            l_doc, l_up = st.columns([3.4, 1.5], vertical_alignment="center")
            with l_doc:
                _render_doc_selector_or_pill(docs, selected_doc, "landing")
            with l_up:
                with st.popover("+ Upload File", use_container_width=True):
                    uploaded = st.file_uploader(
                        "PDF, Word, Excel, CSV, TXT, or Image",
                        type=UPLOAD_TYPES,
                        key="landing_upload",
                    )
                    ingest_landing = bool(uploaded and st.button("Ingest File", use_container_width=True, key="ingest_btn"))
        st.markdown('</div>', unsafe_allow_html=True)
        if ingest_landing and uploaded is not None:
            _run_ingest_ui(uploaded)

        query = st.chat_input("Ask anything about your documents...")
        if query:
            if not selected_doc and docs:
                st.session_state.active_doc = docs[0]
                selected_doc = docs[0]
            st.markdown('<div class="chat-wrap">', unsafe_allow_html=True)
            run_query(query, selected_doc)
            st.markdown('</div>', unsafe_allow_html=True)

    # ── Active chat ──
    else:
        with st.container(border=True):
            st.markdown('<span class="toolbar-marker"></span>', unsafe_allow_html=True)
            t_doc, t_new, t_reset, t_up = st.columns([4.1, 1.3, 1.5, 1.2], vertical_alignment="center")
            with t_doc:
                _render_doc_selector_or_pill(docs, selected_doc, "chat")
            with t_new:
                if st.button("New chat", key="new_chat_btn", use_container_width=True):
                    new_chat()
                    st.rerun()
            with t_reset:
                if st.button("Reset memory", key="reset_mem_btn", use_container_width=True):
                    reset_memory()
                    st.rerun()
            ingest_chat = False
            uploaded_chat = None
            with t_up:
                with st.popover("+ File", use_container_width=True):
                    uploaded_chat = st.file_uploader(
                        "Upload PDF, Word, Excel, CSV, TXT, or Image",
                        type=UPLOAD_TYPES,
                        key="chat_upload",
                    )
                    ingest_chat = bool(uploaded_chat and st.button("Ingest File", use_container_width=True, key="ingest_chat_btn"))
        if ingest_chat and uploaded_chat is not None:
            _run_ingest_ui(uploaded_chat)

        # Messages
        st.markdown('<div class="chat-wrap">', unsafe_allow_html=True)
        for msg_idx, msg in enumerate(st.session_state.messages):
            ts_str = format_time(msg.get("ts", _time.time()))
            if msg["role"] == "user":
                st.markdown(f"""
                <div class="msg-user">
                  <div>
                    <div class="bubble-user">{_html.escape(msg["content"])}</div>
                    <div class="msg-meta" style="justify-content:flex-end;">{ts_str}</div>
                  </div>
                </div>""", unsafe_allow_html=True)
            else:
                render_ai_message(msg, msg_idx, selected_doc or "Document")

        query = st.chat_input("Ask a follow-up question...")
        if query:
            run_query(query, selected_doc)

        st.markdown('</div>', unsafe_allow_html=True)