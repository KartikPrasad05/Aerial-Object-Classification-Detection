"""
Shared AeroWatch visual theme, CSS styling, and compact UI components.
"""

import html
import streamlit as st


def inject_aerowatch_theme() -> None:
    """Inject consistent dark navy / slate-grey / cyan AeroWatch styling."""
    st.markdown(
        """
        <style>
        /* Layout spacing */
        .block-container {
            padding-top: 1.5rem;
            padding-bottom: 2.25rem;
            max-width: 1240px;
        }

        /* Sidebar styling */
        section[data-testid="stSidebar"] {
            background-color: #080E1A;
            border-right: 1px solid #1E293B;
        }
        section[data-testid="stSidebar"] .block-container {
            padding-top: 1.25rem;
        }

        /* Page Header */
        .aw-page-header {
            display: flex;
            flex-wrap: wrap;
            justify-content: space-between;
            align-items: flex-end;
            gap: 0.75rem;
            padding-bottom: 0.9rem;
            margin-bottom: 1.25rem;
            border-bottom: 1px solid #1E293B;
        }
        .aw-page-title {
            font-size: 1.45rem;
            font-weight: 650;
            color: #F8FAFC;
            letter-spacing: -0.01em;
            margin: 0;
            line-height: 1.25;
        }
        .aw-page-subtitle {
            font-size: 0.88rem;
            color: #94A3B8;
            margin: 0.25rem 0 0 0;
            line-height: 1.45;
        }
        .aw-header-badge {
            font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
            font-size: 0.72rem;
            font-weight: 600;
            color: #22D3EE;
            background: rgba(34, 211, 238, 0.08);
            border: 1px solid rgba(34, 211, 238, 0.28);
            padding: 0.28rem 0.6rem;
            border-radius: 4px;
            letter-spacing: 0.04em;
            text-transform: uppercase;
            white-space: nowrap;
        }

        /* Compact KPI Cards */
        .aw-kpi-card {
            background: #111A2E;
            border: 1px solid #1E293B;
            border-radius: 8px;
            padding: 0.85rem 1rem;
            height: 100%;
        }
        .aw-kpi-label {
            font-size: 0.72rem;
            font-weight: 600;
            color: #94A3B8;
            text-transform: uppercase;
            letter-spacing: 0.06em;
            margin-bottom: 0.35rem;
        }
        .aw-kpi-value {
            font-size: 1.35rem;
            font-weight: 700;
            color: #F8FAFC;
            line-height: 1.2;
            margin-bottom: 0.25rem;
        }
        .aw-kpi-meta {
            font-size: 0.78rem;
            color: #64748B;
            line-height: 1.35;
        }

        /* Section / Pipeline Cards */
        .aw-card {
            background: #111A2E;
            border: 1px solid #1E293B;
            border-radius: 8px;
            padding: 1rem 1.15rem;
            margin-bottom: 0.85rem;
        }
        .aw-card-title {
            font-size: 0.95rem;
            font-weight: 600;
            color: #F1F5F9;
            margin: 0 0 0.45rem 0;
            display: flex;
            align-items: center;
            justify-content: space-between;
            gap: 0.5rem;
        }
        .aw-card-body {
            font-size: 0.85rem;
            color: #CBD5E1;
            line-height: 1.55;
            margin: 0;
        }
        .aw-card-list {
            margin: 0.55rem 0 0 0;
            padding-left: 1.1rem;
            font-size: 0.82rem;
            color: #94A3B8;
            line-height: 1.6;
        }

        /* Status Pills */
        .aw-pill {
            display: inline-block;
            font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
            font-size: 0.68rem;
            font-weight: 600;
            padding: 0.16rem 0.5rem;
            border-radius: 4px;
            letter-spacing: 0.04em;
            text-transform: uppercase;
            white-space: nowrap;
        }
        .aw-pill-ready {
            color: #34D399;
            background: rgba(16, 185, 129, 0.10);
            border: 1px solid rgba(52, 211, 153, 0.30);
        }
        .aw-pill-missing {
            color: #FBBF24;
            background: rgba(245, 158, 11, 0.10);
            border: 1px solid rgba(251, 191, 36, 0.30);
        }

        /* Registry rows */
        .aw-registry-row {
            display: flex;
            flex-wrap: wrap;
            justify-content: space-between;
            align-items: center;
            gap: 0.5rem;
            padding: 0.55rem 0.75rem;
            background: #0D1526;
            border: 1px solid #1E293B;
            border-radius: 6px;
            margin-bottom: 0.45rem;
        }
        .aw-registry-name {
            font-size: 0.84rem;
            font-weight: 600;
            color: #E2E8F0;
        }
        .aw-registry-path {
            font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
            font-size: 0.74rem;
            color: #64748B;
            word-break: break-all;
        }

        /* Classification Result Card */
        .aw-result-card {
            background: #111A2E;
            border: 1px solid #1E293B;
            border-top: 3px solid #22D3EE;
            border-radius: 8px;
            padding: 1rem 1.15rem;
            margin-bottom: 0.85rem;
        }
        .aw-result-grid {
            display: grid;
            grid-template-columns: 1fr 1fr;
            gap: 0.85rem;
            margin-top: 0.35rem;
        }
        .aw-result-label {
            font-size: 0.72rem;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.06em;
            color: #94A3B8;
        }
        .aw-result-value {
            font-size: 1.55rem;
            font-weight: 700;
            color: #F8FAFC;
            margin-top: 0.15rem;
        }
        .aw-result-accent {
            color: #22D3EE;
        }

        /* Empty / Notice states */
        .aw-notice {
            background: #0F172A;
            border: 1px solid #1E293B;
            border-left: 3px solid #64748B;
            border-radius: 6px;
            padding: 0.85rem 1rem;
            font-size: 0.84rem;
            color: #CBD5E1;
            line-height: 1.5;
        }
        .aw-notice-warn {
            border-left-color: #F59E0B;
            background: rgba(245, 158, 11, 0.06);
        }
        .aw-notice-cyan {
            border-left-color: #22D3EE;
            background: rgba(34, 211, 238, 0.05);
        }

        /* Section subheading */
        .aw-section-label {
            font-size: 0.76rem;
            font-weight: 700;
            color: #94A3B8;
            text-transform: uppercase;
            letter-spacing: 0.08em;
            margin: 0.9rem 0 0.55rem 0;
        }

        /* File uploader polish */
        section[data-testid="stFileUploaderDropzone"] {
            background-color: #0F172A;
            border: 1px dashed #334155;
            border-radius: 8px;
        }
        section[data-testid="stFileUploaderDropzone"]:hover {
            border-color: #22D3EE;
        }

        /* Primary button polish */
        button[kind="primary"] {
            background-color: #0891B2;
            border: 1px solid #22D3EE;
            color: #F8FAFC;
            font-weight: 600;
        }
        button[kind="primary"]:hover {
            background-color: #0E7490;
            border-color: #67E8F9;
        }

        /* Hide default Streamlit footer/menu clutter subtly */
        #MainMenu {visibility: hidden;}
        footer {visibility: hidden;}
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_page_header(title: str, subtitle: str, badge: str = "") -> None:
    """Render a compact, consistent AeroWatch page header."""
    safe_title = html.escape(title)
    safe_subtitle = html.escape(subtitle)
    badge_html = (
        f'<span class="aw-header-badge">{html.escape(badge)}</span>' if badge else ""
    )
    st.markdown(
        f"""
        <div class="aw-page-header">
            <div>
                <h1 class="aw-page-title">{safe_title}</h1>
                <p class="aw-page-subtitle">{safe_subtitle}</p>
            </div>
            {badge_html}
        </div>
        """,
        unsafe_allow_html=True,
    )


def status_pill_html(
    available: bool,
    ready_text: str = "Weights Ready",
    missing_text: str = "Weights Missing",
) -> str:
    """Return an HTML status badge string."""
    if available:
        return f'<span class="aw-pill aw-pill-ready">{html.escape(ready_text)}</span>'
    return f'<span class="aw-pill aw-pill-missing">{html.escape(missing_text)}</span>'
