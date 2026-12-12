"""
Custom CSS and Modern AgriTech Design System for Streamlit Frontend.
Provides glassmorphism, responsive metric cards, glowing status badges,
and high-tech dark/emerald accents for a world-class UI.
"""

import streamlit as st


def inject_custom_css():
    """Inject modern high-tech AgriTech CSS styling into the Streamlit app."""
    custom_css = """
    <style>
        /* Base typography & fonts */
        @import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&family=JetBrains+Mono:wght@400;600&display=swap');

        html, body, [class*="css"] {
            font-family: 'Plus Jakarta Sans', sans-serif;
        }

        /* Top Bar / Header styling */
        .agri-hero {
            background: linear-gradient(135deg, #0d2818 0%, #1b4332 50%, #2d6a4f 100%);
            padding: 24px 30px;
            border-radius: 18px;
            color: #ffffff;
            margin-bottom: 24px;
            box-shadow: 0 10px 25px -5px rgba(13, 40, 24, 0.4), 0 8px 10px -6px rgba(13, 40, 24, 0.3);
            border: 1px solid rgba(82, 183, 136, 0.3);
            position: relative;
            overflow: hidden;
        }

        .agri-hero::after {
            content: "";
            position: absolute;
            top: -50%;
            right: -10%;
            width: 300px;
            height: 300px;
            background: radial-gradient(circle, rgba(0, 230, 118, 0.15) 0%, rgba(0,0,0,0) 70%);
            pointer-events: none;
        }

        .agri-hero-title {
            font-size: 2.1rem;
            font-weight: 800;
            letter-spacing: -0.02em;
            margin: 0;
            background: linear-gradient(90deg, #ffffff 0%, #d8f3dc 60%, #52b788 100%);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
        }

        .agri-hero-sub {
            font-size: 1.05rem;
            color: #b7e4c7;
            margin-top: 6px;
            font-weight: 500;
        }

        /* Status Badge Pills */
        .status-badge-container {
            display: flex;
            gap: 12px;
            flex-wrap: wrap;
            margin-top: 14px;
        }

        .status-pill {
            display: inline-flex;
            align-items: center;
            gap: 6px;
            padding: 4px 12px;
            border-radius: 20px;
            font-size: 0.78rem;
            font-weight: 600;
            background: rgba(255, 255, 255, 0.1);
            backdrop-filter: blur(8px);
            border: 1px solid rgba(255, 255, 255, 0.15);
            color: #d8f3dc;
            letter-spacing: 0.02em;
        }

        .pulse-dot {
            width: 8px;
            height: 8px;
            background-color: #00e676;
            border-radius: 50%;
            box-shadow: 0 0 8px #00e676;
            animation: pulse 2s infinite;
        }

        @keyframes pulse {
            0% { transform: scale(0.95); box-shadow: 0 0 0 0 rgba(0, 230, 118, 0.7); }
            70% { transform: scale(1); box-shadow: 0 0 0 8px rgba(0, 230, 118, 0); }
            100% { transform: scale(0.95); box-shadow: 0 0 0 0 rgba(0, 230, 118, 0); }
        }

        /* Glassmorphism Cards */
        .agri-card {
            background: #ffffff;
            border-radius: 16px;
            padding: 20px;
            border: 1px solid #e2e8f0;
            box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.05), 0 2px 4px -2px rgba(0, 0, 0, 0.05);
            margin-bottom: 18px;
            transition: transform 0.2s ease, box-shadow 0.2s ease;
        }

        .agri-card:hover {
            transform: translateY(-2px);
            box-shadow: 0 10px 15px -3px rgba(0, 0, 0, 0.08), 0 4px 6px -4px rgba(0, 0, 0, 0.04);
            border-color: #74c69d;
        }

        /* KPI Metric Cards */
        .kpi-container {
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(210px, 1fr));
            gap: 16px;
            margin-bottom: 22px;
        }

        .kpi-card {
            background: linear-gradient(145deg, #ffffff 0%, #f8fafc 100%);
            border-radius: 14px;
            padding: 16px 18px;
            border: 1px solid #e2e8f0;
            border-left: 4px solid #2d6a4f;
            box-shadow: 0 2px 4px rgba(0,0,0,0.04);
        }

        .kpi-label {
            font-size: 0.8rem;
            text-transform: uppercase;
            letter-spacing: 0.04em;
            color: #64748b;
            font-weight: 600;
        }

        .kpi-value {
            font-size: 1.6rem;
            font-weight: 800;
            color: #1b4332;
            margin: 4px 0;
            font-family: 'Plus Jakarta Sans', sans-serif;
        }

        .kpi-sub {
            font-size: 0.78rem;
            color: #2e7d32;
            font-weight: 600;
            display: flex;
            align-items: center;
            gap: 4px;
        }

        /* Severity Pill for Plant Doctor */
        .severity-badge-critical {
            background-color: #fee2e2;
            color: #b91c1c;
            border: 1px solid #f87171;
            padding: 3px 10px;
            border-radius: 12px;
            font-weight: 700;
            font-size: 0.8rem;
        }

        .severity-badge-moderate {
            background-color: #fef3c7;
            color: #b45309;
            border: 1px solid #fbbf24;
            padding: 3px 10px;
            border-radius: 12px;
            font-weight: 700;
            font-size: 0.8rem;
        }

        .severity-badge-healthy {
            background-color: #dcfce7;
            color: #15803d;
            border: 1px solid #86efac;
            padding: 3px 10px;
            border-radius: 12px;
            font-weight: 700;
            font-size: 0.8rem;
        }

        /* Streamlit Tab Enhancement */
        .stTabs [data-baseweb="tab-list"] {
            gap: 8px;
            background-color: #f1f5f9;
            padding: 6px;
            border-radius: 12px;
            border: 1px solid #e2e8f0;
        }

        .stTabs [data-baseweb="tab"] {
            border-radius: 8px;
            padding: 8px 16px;
            font-weight: 600;
            color: #475569;
            border: none;
            transition: all 0.2s ease;
        }

        .stTabs [aria-selected="true"] {
            background-color: #1b4332 !important;
            color: #ffffff !important;
            box-shadow: 0 4px 6px -1px rgba(27, 67, 50, 0.2);
        }

        /* Custom Audio Player Container */
        .audio-container {
            background: linear-gradient(135deg, #f0fdf4 0%, #dcfce7 100%);
            border: 1px solid #86efac;
            border-radius: 12px;
            padding: 14px;
            margin: 12px 0;
        }

        /* Download Button Custom Styling */
        div.stDownloadButton > button {
            background: linear-gradient(135deg, #1b4332 0%, #2d6a4f 100%) !important;
            color: #ffffff !important;
            font-weight: 700 !important;
            border-radius: 10px !important;
            border: none !important;
            padding: 10px 22px !important;
            box-shadow: 0 4px 10px rgba(27, 67, 50, 0.3) !important;
            transition: all 0.2s ease !important;
        }

        div.stDownloadButton > button:hover {
            transform: translateY(-2px) !important;
            box-shadow: 0 6px 14px rgba(27, 67, 50, 0.4) !important;
        }
    </style>
    """
    st.markdown(custom_css, unsafe_allow_html=True)


def render_hero_banner(title: str, subtitle: str):
    """Render high-tech modern AgriTech hero banner with animated live status indicators."""
    st.markdown(
        f"""
        <div class="agri-hero">
            <h1 class="agri-hero-title">🌾 {title}</h1>
            <div class="agri-hero-sub">{subtitle}</div>
            <div class="status-badge-container">
                <span class="status-pill">
                    <span class="pulse-dot"></span> 12 Autonomous Agents Active
                </span>
                <span class="status-pill">
                    ⚡ Random Forest Pipeline (99.3% Acc)
                </span>
                <span class="status-pill">
                    🛰️ Sentinel-2 NDVI Radar Synced
                </span>
                <span class="status-pill">
                    🔊 Trilingual Speech Engine (EN/HI/TE)
                </span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
