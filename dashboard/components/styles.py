"""Modern commercial SaaS styling (white background, ice-blue accents, dark navy headings)."""

from __future__ import annotations

import streamlit as st


def inject_theme_css(theme_mode: str = "Light Clean") -> None:
    """Apply responsive light/ice-blue commercial desktop UI styling."""
    bg_app = "#FFFFFF" if theme_mode == "Light Clean" else "#F4F9FF"
    bg_sidebar = "#F3F8FF" if theme_mode == "Light Clean" else "#EBF4FF"

    st.markdown(
        f"""
        <style>
        .stApp {{
            background-color: {bg_app};
            color: #0F172A;
            font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Inter, sans-serif;
        }}
        [data-testid="stSidebar"] {{
            background-color: {bg_sidebar};
            border-right: 1px solid #D6E9FF;
        }}
        .sv-header-card {{
            background: linear-gradient(120deg, #F0F8FF 0%, #E0F2FE 100%);
            border: 1px solid #BAE6FD;
            border-radius: 14px;
            padding: 1.1rem 1.4rem;
            box-shadow: 0 2px 10px rgba(2, 132, 199, 0.08);
            margin-bottom: 1.2rem;
        }}
        .sv-brand-title {{
            margin: 0;
            font-size: 1.7rem;
            font-weight: 800;
            color: #0C2D48;
            letter-spacing: -0.02em;
        }}
        .sv-tagline {{
            margin: 0.15rem 0 0 0;
            font-size: 0.98rem;
            font-weight: 600;
            color: #0369A1;
        }}
        .sv-subtitle {{
            margin: 0.15rem 0 0 0;
            font-size: 0.86rem;
            color: #475569;
        }}
        .sv-card {{
            background-color: #FFFFFF;
            border: 1px solid #DCEEFF;
            border-radius: 12px;
            padding: 1.05rem 1.15rem;
            box-shadow: 0 2px 8px rgba(15, 23, 42, 0.04);
            margin-bottom: 0.75rem;
        }}
        .sv-feature-card {{
            background: linear-gradient(180deg, #FFFFFF 0%, #F7FBFF 100%);
            border: 1px solid #CFE7FF;
            border-radius: 14px;
            padding: 1.2rem;
            box-shadow: 0 4px 12px rgba(2, 132, 199, 0.06);
            min-height: 145px;
            margin-bottom: 0.5rem;
        }}
        .sv-card-label {{
            font-size: 0.78rem;
            font-weight: 600;
            color: #64748B;
            margin-bottom: 0.3rem;
        }}
        .sv-card-value {{
            font-size: 1.12rem;
            font-weight: 700;
            color: #0C2D48;
            line-height: 1.3;
        }}
        .sv-card-sub {{
            font-size: 0.82rem;
            color: #475569;
            margin-top: 0.3rem;
            line-height: 1.4;
        }}
        .sv-pill {{
            display: inline-block;
            padding: 0.2rem 0.65rem;
            border-radius: 999px;
            font-size: 0.76rem;
            font-weight: 600;
            margin-top: 0.4rem;
        }}
        .pill-ok {{
            background-color: #DCFCE7;
            color: #166534;
        }}
        .pill-info {{
            background-color: #E0F2FE;
            color: #0369A1;
        }}
        .pill-warn {{
            background-color: #FEF3C7;
            color: #92400E;
        }}
        .pill-off {{
            background-color: #F1F5F9;
            color: #475569;
        }}
        .sv-step-box {{
            background-color: #F8FBFF;
            border: 1px solid #D9ECFF;
            border-radius: 12px;
            padding: 1rem;
            text-align: center;
        }}
        .sv-step-num {{
            display: inline-flex;
            align-items: center;
            justify-content: center;
            width: 30px;
            height: 30px;
            border-radius: 999px;
            background-color: #0284C7;
            color: #FFFFFF;
            font-weight: 700;
            margin-bottom: 0.4rem;
        }}
        .sv-empty-box {{
            background-color: #F8FBFF;
            border: 2px dashed #93C5FD;
            border-radius: 12px;
            min-height: 220px;
            display: flex;
            flex-direction: column;
            align-items: center;
            justify-content: center;
            text-align: center;
            padding: 1.5rem;
            color: #334155;
        }}
        .sv-safety-note {{
            background-color: #F0F9FF;
            border: 1px solid #BAE6FD;
            border-left: 4px solid #0284C7;
            border-radius: 10px;
            padding: 0.85rem 1rem;
            font-size: 0.88rem;
            color: #0C4A6E;
            margin-top: 0.5rem;
        }}
        div.stButton > button[kind="primary"] {{
            background-color: #0284C7;
            border-color: #0284C7;
            color: #FFFFFF;
            border-radius: 10px;
            font-weight: 600;
        }}
        div.stButton > button[kind="primary"]:hover {{
            background-color: #0369A1;
            border-color: #0369A1;
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )
