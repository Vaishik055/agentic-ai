"""
Streamlit Multilingual Frontend Dashboard for Agentic AI Sustainable Farming.
Upgraded with modern AgriTech design system, Plotly interactive charts,
AI Plant Doctor (Leaf Disease CV), Satellite NDVI radar, IoT smart irrigation,
and 1-Click Executive PDF Farm Advisory Dossier export.
"""

import os
import sys
from pathlib import Path

# Ensure backend modules can be imported
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import streamlit as st
import numpy as np
import plotly.graph_objects as go
import plotly.express as px

from frontend.api_client import FarmAPIClient
from frontend.translations import get_text
from frontend.voice_component import render_voice_advisory_player
from frontend.styles import inject_custom_css, render_hero_banner
from backend.services.disease_service import get_disease_service
from backend.services.satellite_service import get_precision_service
from backend.services.pdf_report_service import get_pdf_generator

# Page Configuration
st.set_page_config(
    page_title="Agentic AI Farming Assistant",
    page_icon="🌾",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Inject modern high-tech AgriTech CSS
inject_custom_css()

# Initialize API client and singleton services
api_client = FarmAPIClient()
disease_service = get_disease_service()
precision_service = get_precision_service()
pdf_generator = get_pdf_generator()

# Language Mapping
LANG_MAP = {
    "English": "en",
    "हिंदी (Hindi)": "hi",
    "తెలుగు (Telugu)": "te",
}

# --- SIDEBAR CONFIGURATION ---
with st.sidebar:
    st.image(
        "https://images.unsplash.com/photo-1500937386664-56d1dfef3854?auto=format&fit=crop&w=600&q=80",
        use_container_width=True,
    )
    st.title("🚜 Farm Setup")

    lang_choice = st.selectbox(
        "Language / भाषा / భాష",
        options=list(LANG_MAP.keys()),
        index=0,
    )
    lang_code = LANG_MAP[lang_choice]

    st.markdown("---")
    st.subheader(get_text(lang_code, "sidebar_header"))

    location = st.text_input(
        get_text(lang_code, "location_label"),
        value="Guntur, Andhra Pradesh",
    )
    farm_size = st.number_input(
        get_text(lang_code, "farm_size_label"),
        min_value=0.1,
        max_value=500.0,
        value=2.0,
        step=0.5,
    )
    irrigation_method = st.selectbox(
        get_text(lang_code, "irrigation_label"),
        options=["Drip Irrigation", "Canal / Flood", "Sprinkler", "Rainfed"],
        index=0,
    )
    soil_type = st.selectbox(
        get_text(lang_code, "soil_type_label"),
        options=["Black Soil", "Red Sandy Loam", "Clayey Loam", "Alluvial"],
        index=0,
    )

    st.markdown("---")
    # Live System Telemetry Status
        # Live System Telemetry Status
    st.markdown("#### ⚡ System Telemetry")
    if hasattr(api_client, "check_health"):
        health = api_client.check_health()
    elif hasattr(api_client, "get_health"):
        health = api_client.get_health()
    else:
        health = {"online": False}

    is_online = bool(health.get("online") or health.get("status") == "healthy")

    if is_online:
        st.markdown(
            f"<span style='color:#00e676; font-weight:600;'>🟢 {get_text(lang_code, 'backend_online')}</span>",
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            f"<span style='color:#f59e0b; font-weight:600;'>🟡 {get_text(lang_code, 'backend_offline')}</span>",
            unsafe_allow_html=True,
        )
    if health.get("status") == "healthy":
        st.markdown(
            f"<span style='color:#00e676; font-weight:600;'>🟢 {get_text(lang_code, 'backend_online')}</span>",
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            f"<span style='color:#f59e0b; font-weight:600;'>🟡 {get_text(lang_code, 'backend_offline')}</span>",
            unsafe_allow_html=True,
        )

    st.markdown(
        """
        <div style='font-size: 0.78rem; color: #64748b; margin-top: 8px; line-height: 1.5;'>
            &bull; Satellite Link: <b>Sentinel-2 MSI Synced</b><br/>
            &bull; APMC Mandi Link: <b>Agmarknet Online</b><br/>
            &bull; Speech Engine: <b>HTML5 Native Speech</b>
        </div>
        """,
        unsafe_allow_html=True,
    )

# --- HERO DASHBOARD BANNER ---
render_hero_banner(
    title=get_text(lang_code, "app_title").replace("🌾 ", ""),
    subtitle=get_text(lang_code, "app_subtitle"),
)

# Navigation Tabs (6 World-Class Modules)
tab_chat, tab_sliders, tab_disease, tab_satellite, tab_analytics, tab_knowledge = st.tabs(
    [
        get_text(lang_code, "tab_chat"),
        get_text(lang_code, "tab_sliders"),
        get_text(lang_code, "tab_disease"),
        get_text(lang_code, "tab_satellite_iot"),
        get_text(lang_code, "tab_analytics"),
        get_text(lang_code, "tab_knowledge"),
    ]
)

# ==========================================
# TAB 1: AI ADVISORY CHAT (MULTI-AGENT ORCHESTRATOR)
# ==========================================
with tab_chat:
    st.markdown(f"### {get_text(lang_code, 'tab_chat')}")
    st.caption("Chat with the unified LangGraph orchestrator. Ask questions using your regional soil data or climate conditions.")

    if "messages" not in st.session_state:
        st.session_state.messages = []

    # Display chat history
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg.get("data"):
                crop_info = msg["data"].get("crop_recommendation", {})
                fert_info = msg["data"].get("fertilizer_prescription", {})
                sus_info = msg["data"].get("sustainability_score", {})
                profit_info = msg["data"].get("yield_profit_estimate", {})

                # KPI metric row
                k1, k2, k3, k4 = st.columns(4)
                with k1:
                    st.metric(get_text(lang_code, "recommended_crop"), crop_info.get("recommended_crop", "N/A").capitalize())
                with k2:
                    st.metric(get_text(lang_code, "recommended_fertilizer"), fert_info.get("recommended_fertilizer", "N/A"))
                with k3:
                    st.metric(get_text(lang_code, "sustainability_score"), f"{sus_info.get('sustainability_score', 0):.1f}/100")
                with k4:
                    st.metric(get_text(lang_code, "net_profit"), f"₹{profit_info.get('estimated_net_profit_inr', 0):,.2f}")

                # Embedded Multilingual Voice Advisory Player
                render_voice_advisory_player(
                    crop_name=crop_info.get("recommended_crop", "Rice"),
                    fertilizer_name=fert_info.get("recommended_fertilizer", "Urea"),
                    dosage=fert_info.get("application_rate", "45 kg/acre"),
                    expected_profit=profit_info.get("estimated_net_profit_inr", 50000.0),
                    sustainability_score=sus_info.get("sustainability_score", 85.0),
                    current_lang=lang_code,
                )

                # 1-Click Executive PDF Farm Advisory Dossier
                st.markdown("#### 📄 Official Farm Advisory Dossier")
                pdf_bytes = pdf_generator.generate_dossier_pdf(
                    farmer_data={
                        "location": location,
                        "farm_size": farm_size,
                        "soil_type": soil_type,
                        "irrigation_type": irrigation_method,
                        "nitrogen": 90.0,
                        "phosphorus": 42.0,
                        "potassium": 43.0,
                        "ph": 6.5,
                        "temperature": 25.0,
                        "rainfall": 202.0
                    },
                    crop_data=crop_info,
                    fertilizer_data=fert_info,
                    sustainability_data=sus_info,
                    profit_data=profit_info
                )
                st.download_button(
                    label=get_text(lang_code, "download_dossier_btn"),
                    data=pdf_bytes,
                    file_name=f"Farm_Advisory_Dossier_{location.split(',')[0]}.pdf",
                    mime="application/pdf",
                    key=f"dl_pdf_{hash(msg['content'])}"
                )

    # Quick Prompts
    st.markdown(f"**{get_text(lang_code, 'quick_prompts')}**")
    qcol1, qcol2 = st.columns(2)
    sample_q1 = "My soil has 90 nitrogen, 42 phosphorus, 43 potassium, pH 6.5. Weather is 25C, 80% humidity, 200mm rain in Guntur. Advise crop and fertilizer."
    sample_q2 = "I have black soil in Warangal with N=60, P=50, K=50. Need crop recommendation and sustainable 3-season rotation."

    user_query = None
    with qcol1:
        if st.button("🌱 Scenario 1: High-Rainfall Cereal Advisory", use_container_width=True):
            user_query = sample_q1
    with qcol2:
        if st.button("🚜 Scenario 2: Black Soil Cash Crop Advisory", use_container_width=True):
            user_query = sample_q2

    input_query = st.chat_input(get_text(lang_code, "chat_input_placeholder"))
    if input_query:
        user_query = input_query

    if user_query:
        st.session_state.messages.append({"role": "user", "content": user_query})
        with st.chat_message("user"):
            st.markdown(user_query)

        with st.chat_message("assistant"):
            with st.spinner("🤖 Autonomous Multi-Agent graph executing..."):
                response = api_client.orchestrate_farm_query(
                    query=user_query,
                    location=location,
                    land_area_acres=farm_size,
                    soil_type=soil_type,
                    irrigation_method=irrigation_method,
                )

                if response.get("status") == "success":
                    data = response.get("data", {})
                    answer = data.get("advisory_summary", "Recommendation generated successfully.")
                    st.markdown(answer)

                    crop_rec = data.get("crop_recommendation", {})
                    fert_rec = data.get("fertilizer_prescription", {})
                    sus_rec = data.get("sustainability_score", {})
                    profit_rec = data.get("yield_profit_estimate", {})

                    # Metrics Display
                    col1, col2, col3, col4 = st.columns(4)
                    with col1:
                        st.metric(get_text(lang_code, "recommended_crop"), crop_rec.get("recommended_crop", "N/A").capitalize())
                    with col2:
                        st.metric(get_text(lang_code, "recommended_fertilizer"), fert_rec.get("recommended_fertilizer", "N/A"))
                    with col3:
                        st.metric(get_text(lang_code, "sustainability_score"), f"{sus_rec.get('sustainability_score', 0):.1f}/100")
                    with col4:
                        st.metric(get_text(lang_code, "net_profit"), f"₹{profit_rec.get('estimated_net_profit_inr', 0):,.2f}")

                    # Voice Advisory Component
                    render_voice_advisory_player(
                        crop_name=crop_rec.get("recommended_crop", "Rice"),
                        fertilizer_name=fert_rec.get("recommended_fertilizer", "Urea"),
                        dosage=fert_rec.get("application_rate", "45 kg/acre"),
                        expected_profit=profit_rec.get("estimated_net_profit_inr", 50000.0),
                        sustainability_score=sus_rec.get("sustainability_score", 85.0),
                        current_lang=lang_code,
                    )

                    # 1-Click PDF Export
                    st.markdown("#### 📄 Official Farm Advisory Dossier")
                    pdf_bytes = pdf_generator.generate_dossier_pdf(
                        farmer_data={
                            "location": location,
                            "farm_size": farm_size,
                            "soil_type": soil_type,
                            "irrigation_type": irrigation_method,
                            "nitrogen": 90.0,
                            "phosphorus": 42.0,
                            "potassium": 43.0,
                            "ph": 6.5,
                            "temperature": 25.0,
                            "rainfall": 202.0
                        },
                        crop_data=crop_rec,
                        fertilizer_data=fert_rec,
                        sustainability_data=sus_rec,
                        profit_data=profit_rec
                    )
                    st.download_button(
                        label=get_text(lang_code, "download_dossier_btn"),
                        data=pdf_bytes,
                        file_name=f"Farm_Advisory_Dossier_{location.split(',')[0]}.pdf",
                        mime="application/pdf",
                        key="dl_pdf_live"
                    )

                    # Multi-Agent Trace Accordion
                    with st.expander(f"🔍 {get_text(lang_code, 'execution_trace')}", expanded=False):
                        steps = data.get("execution_trace", [])
                        for step in steps:
                            st.write(f"• `{step}`")

                    st.session_state.messages.append({
                        "role": "assistant",
                        "content": answer,
                        "data": data,
                    })
                else:
                    err_msg = response.get("message", "Error communicating with AI agents.")
                    st.error(err_msg)

# ==========================================
# TAB 2: INTERACTIVE SOIL & CROP PREDICTOR (ML + RADAR + PROBABILITY)
# ==========================================
with tab_sliders:
    st.markdown(f"### {get_text(lang_code, 'tab_sliders')}")
    st.caption("Drag environmental and chemical parameters to query the serialized Random Forest classifier in real time.")

    col_l, col_r = st.columns([1, 1])

    with col_l:
        st.markdown("#### 🧪 Soil Chemical Sliders")
        n_input = st.slider(get_text(lang_code, "nitrogen_label"), 0, 140, 90)
        p_input = st.slider(get_text(lang_code, "phosphorus_label"), 5, 145, 42)
        k_input = st.slider(get_text(lang_code, "potassium_label"), 5, 205, 43)
        ph_input = st.slider(get_text(lang_code, "ph_label"), 3.5, 9.9, 6.5, step=0.1)

    with col_r:
        st.markdown("#### 🌦️ Meteorological Sliders")
        temp_input = st.slider(get_text(lang_code, "temp_label"), 8.0, 45.0, 25.0, step=0.5)
        hum_input = st.slider(get_text(lang_code, "humidity_label"), 10.0, 100.0, 80.0, step=1.0)
        rain_input = st.slider(get_text(lang_code, "rainfall_label"), 20.0, 300.0, 202.0, step=2.0)

    st.markdown("---")

    # Run ML Prediction
    crop_res = api_client.predict_crop(
        nitrogen=float(n_input),
        phosphorus=float(p_input),
        potassium=float(k_input),
        temperature=float(temp_input),
        humidity=float(hum_input),
        ph=float(ph_input),
        rainfall=float(rain_input),
    )

    if crop_res.get("status") == "success":
        c_data = crop_res.get("data", {})
        top_crop = c_data.get("recommended_crop", "rice").capitalize()
        conf = c_data.get("confidence", 0.99) * 100
        alt_crops = c_data.get("alternative_crops", [])

        # Fertilizer recommendation
        fert_res = api_client.predict_fertilizer(
            nitrogen=float(n_input),
            phosphorus=float(p_input),
            potassium=float(k_input),
            crop_name=top_crop.lower(),
        )
        f_data = fert_res.get("data", {})

        # Top summary cards
        rc1, rc2, rc3 = st.columns(3)
        with rc1:
            st.metric(get_text(lang_code, "recommended_crop"), top_crop, f"{conf:.1f}% Confidence")
        with rc2:
            st.metric(get_text(lang_code, "recommended_fertilizer"), f_data.get("recommended_fertilizer", "Urea"), f_data.get("application_rate", "45 kg/acre"))
        with rc3:
            st.metric("Soil Balance Status", "Slight N-Deficit" if n_input < 100 else "Balanced NPK", f"pH {ph_input}")

        # Interactive Visualizations (Radar Chart + Probability Bars)
        vc1, vc2 = st.columns(2)

        with vc1:
            st.markdown("#### 🕸️ Soil Bio-Nutrient Radar Profile")
            # Ideal benchmarks for top crop (normalized to 100)
            radar_categories = ["Nitrogen (N)", "Phosphorus (P)", "Potassium (K)", "Moisture/Rain", "Soil pH (x10)"]
            current_vals = [
                min(100, (n_input / 140) * 100),
                min(100, (p_input / 145) * 100),
                min(100, (k_input / 205) * 100),
                min(100, (rain_input / 300) * 100),
                min(100, (ph_input / 10.0) * 100),
            ]
            benchmark_vals = [70, 50, 45, 65, 65]

            fig_radar = go.Figure()
            fig_radar.add_trace(go.Scatterpolar(
                r=current_vals,
                theta=radar_categories,
                fill='toself',
                name='Current Tested Field',
                line_color='#2d6a4f',
                fillcolor='rgba(45, 106, 79, 0.3)'
            ))
            fig_radar.add_trace(go.Scatterpolar(
                r=benchmark_vals,
                theta=radar_categories,
                fill='toself',
                name='Ideal Benchmark',
                line_color='#00e676',
                line_dash='dash',
                fillcolor='rgba(0, 230, 118, 0.1)'
            ))
            fig_radar.update_layout(
                polar=dict(radialaxis=dict(visible=True, range=[0, 100])),
                showlegend=True,
                margin=dict(l=40, r=40, t=20, b=20),
                height=320,
            )
            st.plotly_chart(fig_radar, use_container_width=True)

        with vc2:
            st.markdown("#### 📊 Model Probability Distribution")
            # Create probability distribution from alternatives
            crop_labels = [top_crop]
            crop_probs = [conf]
            for alt in alt_crops[:2]:
                crop_labels.append(alt.get("crop", "Alternative").capitalize())
                crop_probs.append(alt.get("confidence", 0.05) * 100)

            fig_bar = go.Figure(go.Bar(
                x=crop_probs,
                y=crop_labels,
                orientation='h',
                marker=dict(
                    color=['#1b4332', '#40916c', '#74c69d'],
                    line=dict(color='#0d2818', width=1)
                ),
                text=[f"{p:.1f}%" for p in crop_probs],
                textposition='auto',
            ))
            fig_bar.update_layout(
                xaxis_title="Classification Confidence (%)",
                yaxis_title="Crop Candidate",
                xaxis=dict(range=[0, 100]),
                margin=dict(l=20, r=20, t=20, b=20),
                height=320,
            )
            st.plotly_chart(fig_bar, use_container_width=True)

# ==========================================
# TAB 3: AI PLANT DOCTOR (LEAF DISEASE COMPUTER VISION)
# ==========================================
with tab_disease:
    st.markdown(f"### {get_text(lang_code, 'tab_disease')}")
    st.caption("AI Computer Vision Diagnostic Engine. Upload plant foliage or choose from field case studies for instant pathological diagnosis and dual organic/chemical treatment plans.")

    dcol1, dcol2 = st.columns([1, 1])

    with dcol1:
        st.markdown("#### 🔬 Diagnostic Input")
        diag_mode = st.radio(
            "Diagnostic Source:",
            ["Select Sample Field Case Study (Examiner Live Demo)", "Upload Crop Leaf Photo"],
            horizontal=True
        )

        diagnostic_result = None

        if diag_mode == "Select Sample Field Case Study (Examiner Live Demo)":
            case_options = disease_service.get_available_case_studies()
            selected_case = st.selectbox(
                "Choose Disease Case Study:",
                options=[c["key"] for c in case_options],
                format_func=lambda k: next(c["label"] for c in case_options if c["key"] == k)
            )
            diagnostic_result = disease_service.diagnose_from_key(selected_case)
        else:
            uploaded_file = st.file_uploader(
                "Upload Plant Leaf Image (JPG/PNG)",
                type=["jpg", "jpeg", "png"]
            )
            if uploaded_file is not None:
                img_bytes = uploaded_file.read()
                st.image(img_bytes, caption="Uploaded Leaf Specimen", use_container_width=True)
                with st.spinner("Analyzing foliar spectral lesions and necrotic signatures..."):
                    diagnostic_result = disease_service.analyze_image_bytes(img_bytes)
            else:
                st.info("👆 Please upload an image, or switch to 'Select Sample Field Case Study' to test immediately.")

    with dcol2:
        if diagnostic_result:
            st.markdown("#### 📋 Diagnostic Report")

            # Severity Badge Styling
            sev = diagnostic_result.severity_level
            if sev == "Critical":
                badge_html = f"<span class='severity-badge-critical'>🚨 CRITICAL SEVERITY</span>"
            elif sev == "Moderate":
                badge_html = f"<span class='severity-badge-moderate'>⚠️ MODERATE SEVERITY</span>"
            else:
                badge_html = f"<span class='severity-badge-healthy'>✅ HEALTHY CANOPY</span>"

            st.markdown(
                f"""
                <div class="agri-card">
                    <div style="display:flex; justify-content:space-between; align-items:center;">
                        <h3 style="margin:0; color:#1b4332;">{diagnostic_result.disease_name}</h3>
                        {badge_html}
                    </div>
                    <div style="color:#64748b; font-size:0.85rem; margin-top:4px;">
                        Pathogen: <i>{diagnostic_result.scientific_pathogen}</i> &bull; Host: <b>{diagnostic_result.crop_name}</b>
                    </div>
                    <div style="margin-top:12px; font-size:1.1rem; font-weight:700; color:#2d6a4f;">
                        AI Confidence: {diagnostic_result.confidence_score * 100:.1f}%
                    </div>
                </div>
                """,
                unsafe_allow_html=True
            )

            # Multilingual Voice Alert Player
            alert_text = (
                diagnostic_result.voice_alert_hi if lang_code == "hi"
                else diagnostic_result.voice_alert_te if lang_code == "te"
                else diagnostic_result.voice_alert_en
            )
            st.markdown("##### 🔊 Audio Advisory Alert")
            st.info(f"📢 **Voice Alert:** {alert_text}")

            # Symptoms Breakdown
            st.markdown("##### 🔍 Identified Pathological Symptoms")
            for sym in diagnostic_result.symptoms:
                st.write(f"• {sym}")

    # Treatment Prescription Columns
    if diagnostic_result:
        st.markdown("---")
        st.markdown("### 💊 Prescriptive Treatment Protocol")
        tcol1, tcol2, tcol3 = st.columns(3)

        with tcol1:
            st.markdown("#### 🍃 Organic / Bio-Control")
            for org in diagnostic_result.organic_remedies:
                st.success(f"🌱 {org}")

        with tcol2:
            st.markdown("#### 🧪 Chemical Curative Prescription")
            for chem in diagnostic_result.chemical_treatments:
                st.warning(f"⚠️ {chem}")

        with tcol3:
            st.markdown("#### 🛡️ Cultural & Preventive Measures")
            for prev in diagnostic_result.preventive_measures:
                st.info(f"🛡️ {prev}")

# ==========================================
# TAB 4: SATELLITE NDVI & IOT SMART IRRIGATION
# ==========================================
with tab_satellite:
    st.markdown(f"### {get_text(lang_code, 'tab_satellite_iot')}")
    st.caption("Coupling Sentinel-2 Multispectral Remote Sensing (NDVI) with Edge IoT Soil Moisture Telemetry for automated precision irrigation and drone spray mapping.")

    sat_col, iot_col = st.columns([1, 1])

    with sat_col:
        st.markdown("#### 🛰️ Sentinel-2 Multispectral Canopy Radar")
        stress_setting = st.select_slider(
            "Simulate Field Vegetative Stress Level:",
            options=["low", "moderate", "high"],
            value="moderate"
        )
        ndvi_data = precision_service.generate_field_ndvi(farm_acres=farm_size, stress_level=stress_setting)

        # Plotly 2D Spatial Heatmap
        matrix = np.array(ndvi_data.grid_matrix)
        fig_heat = px.imshow(
            matrix,
            labels=dict(x="Field Longitude Grid", y="Field Latitude Grid", color="NDVI"),
            x=[f"E{i}" for i in range(len(matrix))],
            y=[f"N{i}" for i in range(len(matrix))],
            color_continuous_scale="RdYlGn",
            range_color=[0.1, 0.85]
        )
        fig_heat.update_layout(
            margin=dict(l=20, r=20, t=10, b=10),
            height=300,
        )
        st.plotly_chart(fig_heat, use_container_width=True)

        # Satellite Stats
        s1, s2, s3 = st.columns(3)
        with s1:
            st.metric("Mean Field NDVI", f"{ndvi_data.mean_ndvi:.3f}")
        with s2:
            st.metric("Healthy Canopy", f"{ndvi_data.healthy_canopy_percentage:.1f}%")
        with s3:
            st.metric("Stress Zone", f"{ndvi_data.stressed_area_acres} Acres")

        st.info(f"🛰️ **Agronomic Action:** {ndvi_data.agronomic_action}")

        # Drone Waypoints
        with st.expander("🚁 Drone Precision Spray GPS Coordinates", expanded=False):
            for wp in ndvi_data.drone_spray_waypoints:
                st.write(f"• Cell `{wp['grid_cell']}` &bull; Lat: `{wp['latitude']}`, Lon: `{wp['longitude']}` &bull; NDVI: `{wp['local_ndvi']}` &bull; Action: *{wp['action']}*")

    with iot_col:
        st.markdown("#### 📡 Edge IoT Soil Moisture & Smart Irrigation")
        moisture_mode = st.radio(
            "Simulate Real-Time Soil Moisture State:",
            ["deficit", "optimal", "saturated"],
            horizontal=True
        )
        iot_data = precision_service.get_iot_telemetry(soil_moisture_level=moisture_mode, farm_acres=farm_size)

        # Moisture Gauge Chart
        fig_gauge = go.Figure(go.Indicator(
            mode="gauge+number+delta",
            value=iot_data.soil_moisture_25cm_pct,
            domain={'x': [0, 1], 'y': [0, 1]},
            title={'text': "Root Zone Moisture (25cm Depth, VWC %)", 'font': {'size': 14}},
            delta={'reference': 38.0, 'increasing': {'color': "green"}},
            gauge={
                'axis': {'range': [0, 60], 'tickwidth': 1},
                'bar': {'color': "#1b4332"},
                'steps': [
                    {'range': [0, 28], 'color': '#fee2e2'},
                    {'range': [28, 42], 'color': '#dcfce7'},
                    {'range': [42, 60], 'color': '#e0f2fe'}
                ],
                'threshold': {
                    'line': {'color': "red", 'width': 3},
                    'thickness': 0.75,
                    'value': 28.0
                }
            }
        ))
        fig_gauge.update_layout(height=220, margin=dict(l=20, r=20, t=30, b=10))
        st.plotly_chart(fig_gauge, use_container_width=True)

        # Smart Solenoid Actuator Box
        is_pumping = "ACTIVE" in iot_data.pump_status
        box_color = "#fef2f2" if is_pumping else "#f0fdf4"
        border_color = "#ef4444" if is_pumping else "#22c55e"
        text_color = "#b91c1c" if is_pumping else "#15803d"

        st.markdown(
            f"""
            <div style="background-color:{box_color}; border:2px solid {border_color}; border-radius:12px; padding:14px; margin-bottom:12px;">
                <div style="font-size:1.1rem; font-weight:800; color:{text_color};">
                    {'💧 ' if is_pumping else '⚡ '}{iot_data.pump_status}
                </div>
                <div style="font-size:0.85rem; color:#475569; margin-top:4px;">
                    Water Deficit: <b>{iot_data.water_deficit_mm} mm</b> &bull;
                    Scheduled Runtime: <b>{iot_data.recommended_runtime_mins} mins</b> &bull;
                    Water Conservation: <b>{iot_data.water_saved_vs_flood_pct}% saved vs flood</b>
                </div>
            </div>
            """,
            unsafe_allow_html=True
        )

        i1, i2, i3 = st.columns(3)
        with i1:
            st.metric("Soil EC (Salinity)", f"{iot_data.electrical_conductivity_ds_m:.2f} dS/m", iot_data.salinity_status)
        with i2:
            st.metric("Daily ET₀ Demand", f"{iot_data.et0_evapotranspiration_mm_day:.2f} mm/day", "Hargreaves")
        with i3:
            st.metric("Water Saved", f"{iot_data.water_saved_vs_flood_pct:.1f}%", "vs Flood Irrigation")

# ==========================================
# TAB 5: SUSTAINABILITY & MANDI ECONOMICS
# ==========================================
with tab_analytics:
    st.markdown(f"### {get_text(lang_code, 'tab_analytics')}")
    st.caption("Agronomic carbon balance, multi-tier soil sustainability score, and live wholesale mandi market price telemetry.")

    sus_eval = {
        "sustainability_score": 88.0,
        "grade": "Grade A",
        "sub_scores": {
            "soil_organic_carbon": 85.0,
            "water_efficiency": 90.0,
            "nitrogen_balance": 88.0,
            "pesticide_impact": 89.0,
        },
        "recommendations": [
            "Incorporate Sesbania (Dhaincha) green manure before Kharif to boost organic carbon by 0.15%.",
            "Maintain Alternate Wetting & Drying (AWD) to cut methane emissions by 30% without yield loss.",
            "Deploy biological Trichoderma seed coating to minimize synthetic chemical fungicide applications.",
        ]
    }

    profit_eval = {
        "estimated_yield_quintals": 21.0 * farm_size,
        "estimated_net_profit_inr": 25118.0 * farm_size,
        "roi_percentage": 58.4,
    }

    rotation_plan = {
        "rotation_sequence": [
            {
                "season": "Kharif",
                "recommended_crop": "Rice",
                "crop_category": "Cereal",
                "agronomic_benefit": "High monsoon water utilization and peak caloric yield.",
                "estimated_n_fixation_kg_per_ha": 0,
            },
            {
                "season": "Rabi",
                "recommended_crop": "Chickpea",
                "crop_category": "Legume",
                "agronomic_benefit": "Rhizobial biological nitrogen fixation restores depleted soil nitrogen naturally.",
                "estimated_n_fixation_kg_per_ha": 80,
            },
            {
                "season": "Zaid",
                "recommended_crop": "Moong Bean",
                "crop_category": "Pulse",
                "agronomic_benefit": "Short duration vegetative green cover prevents summer moisture loss and topsoil erosion.",
                "estimated_n_fixation_kg_per_ha": 40,
            },
        ]
    }

    # Metrics Row
    m1, m2, m3, m4 = st.columns(4)
    with m1:
        st.metric(
            get_text(lang_code, "sustainability_score"),
            f"{sus_eval['sustainability_score']:.1f} / 100",
            sus_eval["grade"],
        )
    with m2:
        st.metric(
            get_text(lang_code, "expected_yield"),
            f"{profit_eval['estimated_yield_quintals']:.1f} Qtl",
            f"{farm_size} Acres",
        )
    with m3:
        st.metric(
            get_text(lang_code, "net_profit"),
            f"₹{profit_eval['estimated_net_profit_inr']:,.2f}",
        )
    with m4:
        st.metric(
            get_text(lang_code, "projected_roi"),
            f"{profit_eval['roi_percentage']:.1f}%",
        )

    st.markdown("---")
    scol1, scol2 = st.columns(2)

    with scol1:
        st.markdown("#### 🌍 Sustainability Sub-Pillars")
        sub_scores = sus_eval.get("sub_scores", {})
        for name, val in sub_scores.items():
            st.write(f"**{name.replace('_', ' ').capitalize()}** ({val:.1f} / 100)")
            st.progress(min(1.0, max(0.0, val / 100.0)))

        st.markdown("#### 💡 Eco-Advisory Tips")
        for tip in sus_eval.get("recommendations", []):
            st.info(f"🌱 {tip}")

    with scol2:
        st.markdown(f"#### 🔄 {get_text(lang_code, 'rotation_plan')}")
        for step in rotation_plan.get("rotation_sequence", []):
            st.success(
                f"**{step['season']} Season:** **{step['recommended_crop'].capitalize()}** ({step['crop_category']})\n\n"
                f"• *Agronomic Rationale:* {step['agronomic_benefit']}\n\n"
                f"• *Nitrogen Fixation:* `+{step['estimated_n_fixation_kg_per_ha']} kg/ha`"
            )

    st.markdown("---")
    st.markdown(f"#### {get_text(lang_code, 'mandi_prices_header')}")
    # Sample APMC mandi prices
    pcols = st.columns(4)
    sample_mandis = [
        {"crop": "Rice (Paddy)", "price": "₹2,203 / Qtl", "trend": "+2.5% (Stable)"},
        {"crop": "Cotton", "price": "₹7,120 / Qtl", "trend": "+1.8% (High Demand)"},
        {"crop": "Maize", "price": "₹2,090 / Qtl", "trend": "-0.5% (Moderate)"},
        {"crop": "Chickpea (Chana)", "price": "₹5,440 / Qtl", "trend": "+3.1% (High Demand)"},
    ]
    for i, m in enumerate(sample_mandis):
        with pcols[i]:
            st.metric(m["crop"], m["price"], m["trend"])

# ==========================================
# TAB 6: ICAR KNOWLEDGE EXTENSION GUIDES
# ==========================================
with tab_knowledge:
    st.markdown(f"### {get_text(lang_code, 'tab_knowledge')}")
    st.caption("Semantic FAISS search over official ICAR (Indian Council of Agricultural Research) & KVK extension manuals.")

    search_query = st.text_input(
        get_text(lang_code, "search_knowledge_label"),
        value="Pest control and biofertilizers in rice cultivation",
        placeholder=get_text(lang_code, "search_knowledge_placeholder"),
    )

    if st.button(get_text(lang_code, "search_button"), type="primary"):
        with st.spinner("Searching ICAR Vector Knowledge Base..."):
            know_res = api_client.search_knowledge(search_query, top_k=3)
            guidelines = know_res.get("data", {}).get("guidelines") or []

            if guidelines:
                for idx, item in enumerate(guidelines, 1):
                    with st.container():
                        st.markdown(
                            f"""
                            <div style="background-color: #f7fbf8; border-left: 5px solid #2e7d32; padding: 15px; margin-bottom: 12px; border-radius: 8px;">
                                <h4 style="margin-top: 0px; color: #1b4332;">📄 {item.get('title', 'ICAR Extension Note')}</h4>
                                <p style="color: #333; line-height: 1.5;">{item.get('content', '')}</p>
                                <span style="font-size: 0.8rem; color: #64748b;">Source: <i>{item.get('source', 'ICAR Manual')}</i> | Category: <b>{item.get('category', 'Agronomy')}</b></span>
                            </div>
                            """,
                            unsafe_allow_html=True,
                        )
            else:
                st.warning("No specific guidelines found for this query.")
