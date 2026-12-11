"""
Bangladesh Real Estate & House Price Predictor
Interactive Web Application powered by Streamlit & Scikit-Learn
"""
import os
import json
import joblib
import pandas as pd
import numpy as np
import streamlit as st
import streamlit.components.v1 as components

st.set_page_config(
    page_title="Bangladesh House Price Predictor",
    page_icon="🏡",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom Styling: Compact Single-Screen Layout + Vibrant Accents
st.markdown("""
<style>
    /* Compact single-page sidebar */
    [data-testid="stSidebar"] {
        padding-top: 0.5rem !important;
    }
    [data-testid="stSidebar"] > div:first-child {
        padding-top: 0.1rem !important;
        padding-bottom: 0.3rem !important;
    }
    .sb-title {
        font-size: 1.2rem;
        font-weight: 800;
        background: linear-gradient(135deg, #2563EB, #7C3AED);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 0.1rem;
    }
    .sb-tag {
        display: inline-block;
        padding: 0.12rem 0.45rem;
        background: rgba(37, 99, 235, 0.12);
        color: #3B82F6;
        border: 1px solid rgba(37, 99, 235, 0.3);
        border-radius: 9999px;
        font-size: 0.7rem;
        font-weight: 600;
        margin-bottom: 0.35rem;
    }
    .stat-pill {
        background-color: var(--secondary-background-color);
        border: 1px solid rgba(128, 128, 128, 0.2);
        border-radius: 8px;
        padding: 0.3rem 0.45rem;
        text-align: center;
        margin-bottom: 0.3rem;
    }
    .stat-val {
        font-size: 1rem;
        font-weight: 800;
        line-height: 1.1;
    }
    .stat-lbl {
        font-size: 0.68rem;
        opacity: 0.75;
    }
    .scope-box {
        background-color: var(--secondary-background-color);
        border: 1px solid rgba(59, 130, 246, 0.3);
        border-left: 3px solid #3B82F6;
        border-radius: 8px;
        padding: 0.4rem 0.6rem;
        font-size: 0.72rem;
        margin-top: 0.3rem;
        margin-bottom: 0.35rem;
    }
    .scope-row {
        font-size: 0.7rem;
        opacity: 0.9;
        margin-bottom: 0.15rem;
    }
    .author-box {
        background-color: var(--secondary-background-color);
        border: 1px solid rgba(99, 102, 241, 0.3);
        border-left: 3px solid #6366F1;
        border-radius: 8px;
        padding: 0.4rem 0.6rem;
        font-size: 0.75rem;
        margin-top: 0.35rem;
    }
    .author-name {
        font-weight: 700;
        color: #6366F1;
        font-size: 0.8rem;
    }
    .author-role {
        font-size: 0.68rem;
        opacity: 0.8;
        margin-bottom: 0.15rem;
    }

    /* Main UI Typography */
    .hero-title {
        font-size: 1.85rem;
        font-weight: 800;
        letter-spacing: -0.5px;
        margin-bottom: 0.05rem;
    }
    .hero-sub {
        font-size: 0.88rem;
        opacity: 0.8;
        margin-bottom: 0.5rem;
    }
    .live-badge {
        display: inline-block;
        padding: 0.15rem 0.5rem;
        background: rgba(16, 185, 129, 0.15);
        color: #10B981;
        border: 1px solid rgba(16, 185, 129, 0.3);
        border-radius: 9999px;
        font-size: 0.72rem;
        font-weight: 700;
        margin-left: 0.4rem;
        vertical-align: middle;
    }
    .val-card-green {
        background: linear-gradient(135deg, rgba(16, 185, 129, 0.12), rgba(5, 150, 105, 0.05));
        border: 1px solid rgba(16, 185, 129, 0.35);
        border-left: 5px solid #10B981;
        border-radius: 10px;
        padding: 0.7rem 0.95rem;
        margin-bottom: 0.4rem;
    }
    .val-card-future {
        background: linear-gradient(135deg, rgba(99, 102, 241, 0.12), rgba(124, 58, 237, 0.06));
        border: 1px solid rgba(99, 102, 241, 0.35);
        border-left: 5px solid #6366F1;
        border-radius: 10px;
        padding: 0.7rem 0.95rem;
        margin-bottom: 0.4rem;
    }
    .val-card-rate {
        background: linear-gradient(135deg, rgba(59, 130, 246, 0.12), rgba(37, 99, 235, 0.05));
        border: 1px solid rgba(59, 130, 246, 0.35);
        border-left: 5px solid #3B82F6;
        border-radius: 10px;
        padding: 0.7rem 0.95rem;
    }
    .big-num-green {
        font-size: 1.6rem;
        font-weight: 800;
        color: #10B981;
        line-height: 1.1;
    }
    .big-num-indigo {
        font-size: 1.6rem;
        font-weight: 800;
        color: #6366F1;
        line-height: 1.1;
    }
    .big-num-blue {
        font-size: 1.6rem;
        font-weight: 800;
        color: #3B82F6;
        line-height: 1.1;
    }
    .growth-pill {
        display: inline-block;
        padding: 0.12rem 0.5rem;
        background: rgba(99, 102, 241, 0.18);
        color: #818CF8;
        border-radius: 9999px;
        font-size: 0.75rem;
        font-weight: 700;
        margin-top: 0.15rem;
    }
    .quant-badge {
        display: inline-block;
        padding: 0.2rem 0.6rem;
        background: rgba(245, 158, 11, 0.15);
        color: #F59E0B;
        border: 1px solid rgba(245, 158, 11, 0.3);
        border-radius: 9999px;
        font-size: 0.75rem;
        font-weight: 700;
        margin-bottom: 0.4rem;
    }
</style>
""", unsafe_allow_html=True)

# Helper function to format price in Bangladeshi currency terms
def format_bdt(val):
    if val >= 10000000:
        crore = val / 10000000
        return f"৳ {crore:.2f} Crore"
    elif val >= 100000:
        lakh = val / 100000
        return f"৳ {lakh:.2f} Lakh"
    else:
        return f"৳ {val:,.0f} BDT"

# Load artifacts with caching
@st.cache_resource
def load_artifacts():
    base_dir = os.path.dirname(os.path.abspath(__file__))
    model_path = os.path.join(base_dir, "models", "model.pkl")
    city_enc_path = os.path.join(base_dir, "models", "label_encoder_city.pkl")
    loc_enc_path = os.path.join(base_dir, "models", "label_encoder_location.pkl")
    map_path = os.path.join(base_dir, "data", "locations", "city_locations_map.json")

    model = joblib.load(model_path)
    city_encoder = joblib.load(city_enc_path)
    loc_encoder = joblib.load(loc_enc_path)

    with open(map_path, "r", encoding="utf-8") as f:
        city_locations = json.load(f)

    return model, city_encoder, loc_encoder, city_locations

@st.cache_data
def load_inflation_and_slides():
    base_dir = os.path.dirname(os.path.abspath(__file__))
    m_path = os.path.join(base_dir, "data", "inflation", "monthly_headline_inflation_2024_2026.csv")
    p_path = os.path.join(base_dir, "data", "inflation", "inflation_projections_2027_onward.csv")
    s_path = os.path.join(base_dir, "data", "presentation_slides_rendered.json")
    if not os.path.exists(s_path):
        s_path = os.path.join(base_dir, "data", "presentation_slides.json")
    raw_path = os.path.join(base_dir, "data", "raw", "house_dataset.csv")

    df_monthly = pd.read_csv(m_path) if os.path.exists(m_path) else None
    df_proj = pd.read_csv(p_path) if os.path.exists(p_path) else None
    raw_sample = pd.read_csv(raw_path, nrows=5) if os.path.exists(raw_path) else None

    slides = []
    if os.path.exists(s_path):
        with open(s_path, "r", encoding="utf-8") as f:
            slides = json.load(f)

    return df_monthly, df_proj, slides, raw_sample

try:
    model, city_encoder, loc_encoder, city_locations = load_artifacts()
    df_monthly, df_proj, slides_data, raw_sample = load_inflation_and_slides()
except Exception as e:
    st.error(f"Error loading system artifacts: {e}")
    st.code(traceback.format_exc())
    st.stop()

# Helper function to compute inflation-adjusted future price
def compute_future_valuation(base_price, target_year, model_type="IMF"):
    rates_imf = {2027: 0.1090, 2028: 0.0685, 2029: 0.0560, 2030: 0.0550}
    rates_bb = {2027: 0.0750, 2028: 0.0600, 2029: 0.0550, 2030: 0.0525}
    rates = rates_imf if model_type == "IMF" else rates_bb

    current_price = base_price
    year_by_year = [(2026, current_price, 0.0)]

    for y in range(2027, target_year + 1):
        r = rates.get(y, rates[2030])
        current_price *= (1 + r)
        growth_pct = ((current_price / base_price) - 1) * 100
        year_by_year.append((y, current_price, growth_pct))

    return current_price, year_by_year

# ============================================================
# COMPACT SIDEBAR (Single-Screen Fit, No Scrollbars)
# ============================================================
with st.sidebar:
    st.markdown('<div class="sb-title">🏢 BD Property Intelligence</div>', unsafe_allow_html=True)
    st.markdown('<div class="sb-tag">Random Forest Regressor • $R^2 = 0.86$</div>', unsafe_allow_html=True)

    # 2x2 Stat Pills
    c1, c2 = st.columns(2)
    with c1:
        st.markdown("""
        <div class="stat-pill" style="border-top: 3px solid #10B981;">
            <div class="stat-val" style="color: #10B981;">0.86</div>
            <div class="stat-lbl">R² Score</div>
        </div>
        <div class="stat-pill" style="border-top: 3px solid #3B82F6;">
            <div class="stat-val" style="color: #3B82F6;">5</div>
            <div class="stat-lbl">Divisions</div>
        </div>
        """, unsafe_allow_html=True)
    with c2:
        st.markdown("""
        <div class="stat-pill" style="border-top: 3px solid #F59E0B;">
            <div class="stat-val" style="color: #F59E0B;">3,865</div>
            <div class="stat-lbl">Listings</div>
        </div>
        <div class="stat-pill" style="border-top: 3px solid #8B5CF6;">
            <div class="stat-val" style="color: #8B5CF6;">97</div>
            <div class="stat-lbl">Locations</div>
        </div>
        """, unsafe_allow_html=True)

    # Geographic Scope Card
    st.markdown("""
    <div class="scope-box">
        <div style="font-size: 0.68rem; text-transform: uppercase; font-weight: 800; color: #3B82F6; margin-bottom: 0.2rem;">Geographic Scope (97 Areas)</div>
        <div class="scope-row"><b>Dhaka:</b> 51 Prime Neighborhoods</div>
        <div class="scope-row"><b>Chattogram:</b> 33 Municipal Wards</div>
        <div class="scope-row"><b>Cumilla:</b> 9 Urban Hubs</div>
        <div class="scope-row"><b>Gazipur & Narayanganj:</b> 4 Industrial Centers</div>
    </div>
    """, unsafe_allow_html=True)

    # Solo Author Box
    st.markdown("""
    <div class="author-box">
        <div style="font-size: 0.68rem; text-transform: uppercase; font-weight: 800; color: #818CF8; margin-bottom: 0.15rem;">Project By</div>
        <div class="author-name">Md. Mahabubur Rahman Santo</div>
        <div class="author-role">Lead System Architect & ML Engineer</div>
        <div style="font-size: 0.68rem; opacity: 0.7; border-top: 1px solid rgba(128,128,128,0.2); padding-top: 0.15rem; margin-top: 0.15rem;">
            North South University • CSE445
        </div>
    </div>
    """, unsafe_allow_html=True)

# ============================================================
# MAIN APPLICATION INTERFACE
# ============================================================
st.markdown('<div class="hero-title">🏡 Bangladesh Real Estate Price Predictor <span class="live-badge">⚡ Real-Time Reactive</span></div>', unsafe_allow_html=True)
st.markdown('<div class="hero-sub">Supervised Machine Learning Valuation & Multi-Year Macro-Inflation Forecasting</div>', unsafe_allow_html=True)

tab_pred, tab_about, tab_quant = st.tabs([
    "🔮 Property Valuation Predictor",
    "📑 About the Project",
    "🚀 Future Expansion & Quantitative Roadmap"
])

# ------------------------------------------------------------
# TAB 1: PROPERTY VALUATION PREDICTOR (Real-Time Reactive, Zero Scroll)
# ------------------------------------------------------------
with tab_pred:
    col_input, col_result = st.columns([1, 1], gap="medium")

    with col_input:
        with st.container(border=True):
            st.markdown("##### 📍 Property Specifications")
            city_display_names = {
                "dhaka": "Dhaka",
                "chattogram": "Chattogram",
                "cumilla": "Cumilla",
                "gazipur": "Gazipur",
                "narayanganj-city": "Narayanganj City"
            }
            c_sel1, c_sel2 = st.columns(2)
            with c_sel1:
                selected_city_key = st.selectbox(
                    "City Division",
                    options=list(city_display_names.keys()),
                    format_func=lambda x: city_display_names.get(x, x),
                    index=0
                )
            with c_sel2:
                available_locations = city_locations.get(selected_city_key, [])
                def_loc_idx = 0
                if "Gulshan" in available_locations:
                    def_loc_idx = available_locations.index("Gulshan")
                selected_location = st.selectbox(
                    "Neighborhood / Area",
                    options=available_locations if available_locations else ["General"],
                    index=def_loc_idx if available_locations else 0
                )

            f_c1, f_c2, f_c3 = st.columns([2, 1, 1])
            with f_c1:
                floor_area = st.number_input("Floor Area (Sq Ft)", min_value=300.0, max_value=15000.0, value=1500.0, step=50.0)
            with f_c2:
                bedrooms = st.number_input("Beds", min_value=1, max_value=10, value=3, step=1)
            with f_c3:
                bathrooms = st.number_input("Baths", min_value=1, max_value=10, value=3, step=1)

            st.markdown("##### ⏳ Multi-Year Inflation Horizon (BBS/BB/IMF)")
            y_col1, y_col2 = st.columns(2)
            with y_col1:
                target_year = st.selectbox(
                    "Forecast Year",
                    options=[2026, 2027, 2028, 2029, 2030, 2032, 2034, 2036],
                    index=0,
                    help="2026: Current market baseline. 2027+: Compounded forward with official BBS/IMF inflation rates."
                )
            with y_col2:
                inflation_model = st.selectbox(
                    "Inflation Baseline",
                    options=["IMF WEO Baseline", "Central Bank Target (BB)"],
                    index=0,
                    help="IMF: WEO medium-term forecast. BB: Central Bank policy target."
                )

    with col_result:
        # Session state gate for clearing / showing prediction
        if "show_prediction" not in st.session_state:
            st.session_state.show_prediction = True

        if st.session_state.show_prediction:
            try:
                city_encoded = city_encoder.transform([selected_city_key])[0]
                loc_encoded = loc_encoder.transform([selected_location])[0]

                features = pd.DataFrame([{
                    'Bedrooms': float(bedrooms),
                    'Bathrooms': float(bathrooms),
                    'Floor_area': float(floor_area),
                    'CityE': city_encoded,
                    'LocationE': loc_encoded
                }])

                base_val = model.predict(features)[0]
                u_rate = base_val / floor_area
                location_str = f"{selected_location}, {city_display_names.get(selected_city_key)}"

                # Card 1: 2026 Baseline Valuation
                st.markdown(f"""
                <div class="val-card-green">
                    <div style="font-size: 0.75rem; font-weight: 700; color: #10B981; text-transform: uppercase;">Current Market Valuation (2026 Baseline)</div>
                    <div class="big-num-green">{format_bdt(base_val)}</div>
                    <div style="font-size: 0.78rem; opacity: 0.85; margin-top: 0.15rem;">Exact Amount: <b>৳ {base_val:,.0f} BDT</b></div>
                </div>
                """, unsafe_allow_html=True)

                # Card 2: Projected Future Valuation (if target year > 2026)
                if target_year > 2026:
                    m_code = "IMF" if "IMF" in inflation_model else "BB"
                    future_val, trajectory = compute_future_valuation(base_val, target_year, m_code)
                    growth_pct = ((future_val / base_val) - 1) * 100
                    growth_diff = future_val - base_val

                    st.markdown(f"""
                    <div class="val-card-future">
                        <div style="font-size: 0.75rem; font-weight: 700; color: #6366F1; text-transform: uppercase;">Forecasted Valuation in {target_year} ({inflation_model})</div>
                        <div class="big-num-indigo">{format_bdt(future_val)}</div>
                        <div class="growth-pill">+{growth_pct:.1f}% (+{format_bdt(growth_diff)})</div>
                    </div>
                    """, unsafe_allow_html=True)

                # Card 3: Unit Rate
                st.markdown(f"""
                <div class="val-card-rate">
                    <div style="font-size: 0.75rem; font-weight: 700; color: #3B82F6; text-transform: uppercase;">Current Unit Rate</div>
                    <div class="big-num-blue">৳ {u_rate:,.0f} <span style="font-size: 0.95rem; opacity: 0.75;">/ sq ft</span></div>
                    <div style="font-size: 0.78rem; opacity: 0.85; margin-top: 0.15rem;">Layout: {floor_area:,.0f} sq ft in <b>{location_str}</b></div>
                </div>
                """, unsafe_allow_html=True)

                # Compact Clear Button directly beneath the cards
                st.markdown("<div style='margin-top: 0.4rem;'></div>", unsafe_allow_html=True)
                clr_c1, clr_c2 = st.columns([1, 1])
                with clr_c1:
                    if st.button("✕ Clear Prediction", key="clear_pred_btn", type="secondary", width="stretch", help="Clear valuation cards from screen"):
                        st.session_state.show_prediction = False
                        st.rerun()

            except Exception as err:
                st.error(f"Inference error: {err}")
        else:
            with st.container(border=True):
                st.info("Valuation cleared from view.")
                if st.button("⚡ Show Valuation", key="show_pred_btn", type="primary", width="stretch"):
                    st.session_state.show_prediction = True
                    st.rerun()


# ------------------------------------------------------------
# TAB 2: ABOUT THE PROJECT (Embedded HTML5 Interactive Presentation Deck)
# ------------------------------------------------------------
with tab_about:
    base_dir = os.path.dirname(os.path.abspath(__file__))
    st.markdown("### 📑 About the Project: Interactive Presentation Deck")
    st.caption("Native HTML5 interactive presentation viewer showcasing Slides 1 to 22 (excluding the work distribution slide). Use the buttons or your keyboard arrow keys to navigate.")

    # Prepare JSON data for the HTML5 Component
    slides_json_str = json.dumps(slides_data)

    # Custom HTML5 / JS Slide Player Component
    html_slide_player = f"""
    <!DOCTYPE html>
    <html>
    <head>
    <meta charset="utf-8">
    <style>
        * {{
            box-sizing: border-box;
            margin: 0;
            padding: 0;
            font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
        }}
        body {{
            background: transparent;
            color: #E2E8F0;
            padding: 4px;
        }}
        .deck-container {{
            background: linear-gradient(145deg, #0F172A, #1E293B);
            border: 1px solid rgba(148, 163, 184, 0.2);
            border-radius: 14px;
            box-shadow: 0 10px 25px -5px rgba(0, 0, 0, 0.4);
            overflow: hidden;
            display: flex;
            flex-direction: column;
            height: 520px;
        }}
        .deck-header {{
            display: flex;
            justify-content: space-between;
            align-items: center;
            padding: 12px 18px;
            background: rgba(15, 23, 42, 0.85);
            border-bottom: 1px solid rgba(148, 163, 184, 0.15);
        }}
        .deck-title {{
            font-size: 14px;
            font-weight: 700;
            color: #60A5FA;
            letter-spacing: 0.5px;
            text-transform: uppercase;
        }}
        .deck-counter {{
            font-size: 13px;
            font-weight: 700;
            background: rgba(99, 102, 241, 0.2);
            color: #A5B4FC;
            border: 1px solid rgba(99, 102, 241, 0.4);
            border-radius: 20px;
            padding: 3px 12px;
        }}
        .progress-bar {{
            height: 4px;
            background: rgba(148, 163, 184, 0.1);
            width: 100%;
        }}
        .progress-fill {{
            height: 100%;
            background: linear-gradient(90deg, #3B82F6, #8B5CF6);
            width: 4.5%;
            transition: width 0.3s ease;
        }}
        .slide-stage {{
            flex: 1;
            padding: 24px 28px;
            overflow-y: auto;
            display: flex;
            flex-direction: column;
        }}
        .slide-heading {{
            font-size: 22px;
            font-weight: 800;
            color: #F8FAFC;
            margin-bottom: 14px;
            border-bottom: 2px solid #3B82F6;
            padding-bottom: 8px;
        }}
        .slide-content-grid {{
            display: flex;
            gap: 20px;
            flex: 1;
            align-items: center;
        }}
        .slide-bullets {{
            flex: 1;
            list-style: none;
            display: flex;
            flex-direction: column;
            gap: 8px;
        }}
        .slide-bullets li {{
            font-size: 14.5px;
            line-height: 1.5;
            color: #CBD5E1;
            background: rgba(30, 41, 59, 0.6);
            padding: 8px 12px;
            border-radius: 6px;
            border-left: 3px solid #3B82F6;
        }}
        .slide-media {{
            flex: 1;
            display: flex;
            flex-wrap: wrap;
            gap: 12px;
            justify-content: center;
            align-items: center;
        }}
        .slide-media img {{
            max-width: 100%;
            max-height: 280px;
            border-radius: 8px;
            border: 1px solid rgba(148, 163, 184, 0.2);
            object-fit: contain;
            background: #020617;
            padding: 4px;
        }}
        .deck-footer {{
            display: flex;
            justify-content: space-between;
            align-items: center;
            padding: 10px 18px;
            background: rgba(15, 23, 42, 0.85);
            border-top: 1px solid rgba(148, 163, 184, 0.15);
        }}
        .btn {{
            background: #2563EB;
            color: #FFFFFF;
            border: none;
            border-radius: 6px;
            padding: 7px 16px;
            font-size: 13px;
            font-weight: 700;
            cursor: pointer;
            transition: all 0.2s ease;
            display: inline-flex;
            align-items: center;
            gap: 6px;
        }}
        .btn:hover {{
            background: #1D4ED8;
            transform: translateY(-1px);
        }}
        .btn:disabled {{
            opacity: 0.4;
            cursor: not-allowed;
            transform: none;
        }}
        .btn-secondary {{
            background: rgba(148, 163, 184, 0.15);
            color: #E2E8F0;
        }}
        .btn-secondary:hover {{
            background: rgba(148, 163, 184, 0.25);
        }}
    </style>
    </head>
    <body>
    <div class="deck-container">
        <div class="deck-header">
            <span class="deck-title">🎯 CSE445 Machine Learning Project Presentation</span>
            <span class="deck-counter" id="counter">Slide 1 / 22</span>
        </div>
        <div class="progress-bar">
            <div class="progress-fill" id="progress"></div>
        </div>
        <div class="slide-stage" id="stage">
            <!-- Dynamic Content -->
        </div>
        <div class="deck-footer">
            <button class="btn btn-secondary" id="prevBtn" onclick="prevSlide()">◀ Previous</button>
            <span style="font-size: 12px; opacity: 0.7;">Use ◀ / ▶ keyboard arrows or buttons to navigate</span>
            <button class="btn" id="nextBtn" onclick="nextSlide()">Next ▶</button>
        </div>
    </div>

    <script>
        const slides = {slides_json_str};
        let currentIdx = 0;

        function renderSlide() {{
            const s = slides[currentIdx];
            document.getElementById('counter').innerText = `Slide ${{s.slide_num}} / ${{slides.length}}`;
            document.getElementById('progress').style.width = `${{((currentIdx + 1) / slides.length) * 100}}%`;
            document.getElementById('prevBtn').disabled = currentIdx === 0;
            document.getElementById('nextBtn').disabled = currentIdx === slides.length - 1;

            let bulletsHtml = '';
            if (s.body && s.body.length > 0) {{
                bulletsHtml = '<ul class="slide-bullets">' + 
                    s.body.filter(b => b && b.trim() !== ':').map(b => `<li>${{b}}</li>`).join('') + 
                    '</ul>';
            }}

            let mediaHtml = '';
            if (s.images_data && s.images_data.length > 0) {{
                mediaHtml = '<div class="slide-media">' + 
                    s.images_data.map(img => `<img src="${{img.data_uri}}" alt="${{img.name}}" />`).join('') + 
                    '</div>';
            }}

            const stage = document.getElementById('stage');
            stage.innerHTML = `
                <div class="slide-heading">${{s.title}}</div>
                <div class="slide-content-grid">
                    ${{bulletsHtml}}
                    ${{mediaHtml}}
                </div>
            `;
        }}

        function nextSlide() {{
            if (currentIdx < slides.length - 1) {{
                currentIdx++;
                renderSlide();
            }}
        }}

        function prevSlide() {{
            if (currentIdx > 0) {{
                currentIdx--;
                renderSlide();
            }}
        }}

        window.addEventListener('keydown', (e) => {{
            if (e.key === 'ArrowRight' || e.key === 'Space') {{
                nextSlide();
            }} else if (e.key === 'ArrowLeft') {{
                prevSlide();
            }}
        }});

        renderSlide();
    </script>
    </body>
    </html>
    """

    components.html(html_slide_player, height=540, scrolling=False)

    st.divider()

    # Part 1: Forecasting by Inflation (Macro Modeling)
    st.markdown("#### 📈 Multi-Year Forecasting by Inflation (Macro Modeling)")
    st.write("""
    The original training listings were captured during 2024. To keep valuations relevant for present-day transactions (2026) 
    and project future appreciation up to 10 years ahead (2027–2036), the system compounds valuations using official 
    macroeconomic datasets from the **Bangladesh Bureau of Statistics (BBS)**, **Bangladesh Bank (BB)**, and the **International Monetary Fund (IMF)**.
    """)

    inf_col1, inf_col2 = st.columns(2)
    with inf_col1:
        st.markdown("**1. Official Monthly Headline CPI Inflation (2024–2026)**")
        st.caption("Compiled by BBS • 34 Months Point-to-Point Inflation (%)")
        if df_monthly is not None:
            st.dataframe(df_monthly, width="stretch", height=240)
    with inf_col2:
        st.markdown("**2. Medium- and Long-Term Projections (2027 Onward)**")
        st.caption("Central Bank Targets (BB) & IMF WEO Baseline Projections (%)")
        if df_proj is not None:
            st.dataframe(df_proj, width="stretch", height=240)

    st.divider()

    # Part 2: Project Details & Visuals (Stacked Vertically One Below Another)
    st.markdown("#### 🔍 Project Details & Visuals")

    # Item 1: Dataset & Regional Scope
    with st.container(border=True):
        st.markdown("##### 1. Dataset & Regional Scope")
        st.write("""
        The foundational dataset contains **3,865 multi-variable property records** spanning 5 key administrative divisions:
        **Dhaka** (51 prime neighborhoods), **Chattogram** (33 municipal wards), **Cumilla** (9 urban hubs), **Gazipur** (2 industrial zones), and **Narayanganj City** (2 commercial zones).
        Physical features modeled include floor area (sq ft), room configurations (bedrooms, bathrooms), floor level, and occupancy status.
        """)
        if raw_sample is not None:
            st.dataframe(raw_sample, width="stretch")

    # Item 2: Machine Learning Preprocessing Pipeline
    with st.container(border=True):
        st.markdown("##### 2. Machine Learning Preprocessing Pipeline")
        st.write("""
        The structured data engineering workflow transforms raw, unstructured real estate entries into optimized feature tensors:
        - **Data Ingestion & Imputation:** Statistical imputation for missing floor levels and occupancy statuses.
        - **Categorical Encoding:** Label Encoding across 97 regional submarkets; One-Hot Encoding for linear baseline comparisons.
        - **Min-Max Scaling:** Normalized square footage and pricing distributions to prevent feature dominance in gradient calculations.
        - **Artifact Serialization:** Exported estimators, encoders, and target scalers as decoupled `.pkl` binaries via Joblib.
        """)
        p_img = os.path.join(base_dir, "assets", "ml_pipeline_diagram.png")
        if os.path.exists(p_img):
            st.image(p_img, caption="Complete Supervised Machine Learning Pipeline", width="stretch")

    # Item 3: Model Benchmarking & Performance
    with st.container(border=True):
        st.markdown("##### 3. Model Benchmarking & Performance")
        st.write("""
        Five distinct regression architectures were benchmarked on unseen test partitions. The optimized **Random Forest Regressor** 
        secured the winning position with an **R² score of 0.8619** and the lowest Mean Squared Error (**0.000586**), demonstrating superior non-linear pattern capture over SVR, KNN, and Linear Regression.
        """)
        
        bench_cols = st.columns([1, 1])
        with bench_cols[0]:
            st.markdown("""
            | Model Architecture | Mean Squared Error (MSE) | R² Score | Status |
            | :--- | :---: | :---: | :---: |
            | **Random Forest Regressor** | **0.000586** | **0.8619** | 🏆 **Best Performing** |
            | **KNN Regressor (k=5)** | 0.000746 | 0.8242 | Strong Baseline |
            | **XGBoost Regressor** | 0.000773 | 0.8178 | Runner-Up |
            | **Support Vector Regressor (SVR - RBF)** | 0.000938 | 0.7790 | Stable |
            | **Linear Regression** | 0.002652 | 0.3753 | High Bias |
            """)
        with bench_cols[1]:
            b_img = os.path.join(base_dir, "assets", "MSEvsR2.png")
            if os.path.exists(b_img):
                st.image(b_img, caption="MSE vs R² Comparative Benchmark", width="stretch")


# ------------------------------------------------------------
# TAB 3: FUTURE EXPANSION & QUANTITATIVE ROADMAP (Jim Simons Vision)
# ------------------------------------------------------------
with tab_quant:
    st.markdown('<div class="quant-badge">Quantitative Research & Multi-Factor Modeling</div>', unsafe_allow_html=True)
    st.markdown("### 🚀 Future Expansion: The Jim Simons Quantitative Approach to Real Estate")
    st.write("""
    To move beyond static regression models, the next phase of this project is inspired by **Jim Simons**—the legendary mathematician, billionaire, 
    and founder of **Renaissance Technologies (Medallion Fund)**, who revolutionized quantitative finance by replacing subjective opinions with mathematical algorithms, 
    statistical signal processing, pattern recognition, and non-linear machine learning.
    """)

    st.markdown("#### 🧠 Translating the Medallion Philosophy to Bangladesh Property Markets")
    q1, q2 = st.columns(2)
    with q1:
        with st.container(border=True):
            st.markdown("**1. Macroeconomic Multi-Factor Alpha Model**")
            st.write("""
            - Integrate the official BBS monthly headline CPI dataset with Bangladesh Bank repo rates, commercial home loan rates, and foreign remittance inflows.
            - Model construction material inflation indices (cement, rod/steel, brick, labor costs) to capture replacement cost pressure on property pricing.
            """)
        with st.container(border=True):
            st.markdown("**2. Market Regime Detection (Hidden Markov Models)**")
            st.write("""
            - Deploy Hidden Markov Models (HMM) to classify localized real estate cycles into distinct market regimes: **Rapid Expansion**, **Price Stagnation**, or **Liquidity Compression**.
            - Dynamically adjust valuation parameters based on active market regime states.
            """)
    with q2:
        with st.container(border=True):
            st.markdown("**3. Continuous High-Frequency Web Scraper Daemon**")
            st.write("""
            - Automated scheduled scrapers (`Playwright` / `BeautifulSoup`) ingesting live listings monthly from real estate portals (Bproperty, Bikroy, PropertyPigeon).
            - Streaming data updates pipeline without manual human intervention.
            """)
        with st.container(border=True):
            st.markdown("**4. Geospatial Infrastructure Graph Embeddings**")
            st.write("""
            - Model urban price surges driven by mega-infrastructure: distance to Dhaka Metro Rail (MRT Line-6) stations, Dhaka Elevated Expressway ramps, and road widths.
            - Feed spatial vectors into Graph Neural Networks (GNNs) for neighborhood-level appreciation forecasts.
            """)

    st.divider()

    # Embedded Inflation Datasets
    st.markdown("#### 📊 Integrated Macroeconomic Inflation Datasets")
    st.write("These empirical datasets provide the baseline compounding vectors for multi-year forecasting:")
    d_c1, d_c2 = st.columns(2)
    with d_c1:
        st.markdown("**1. Monthly Headline CPI Inflation (2024–2026)**")
        st.caption("Compiled by Bangladesh Bureau of Statistics (BBS) • 34 Months")
        if df_monthly is not None:
            st.dataframe(df_monthly, width="stretch", height=280)
    with d_c2:
        st.markdown("**2. Medium- and Long-Term Projections (2027 Onward)**")
        st.caption("Bangladesh Bank (BB) Targets & IMF WEO Baseline Projections")
        if df_proj is not None:
            st.dataframe(df_proj, width="stretch", height=280)
