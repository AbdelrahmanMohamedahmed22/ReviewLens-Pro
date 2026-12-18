def apply_design(st):
    st.markdown("""
    <style>
    .block-container {
        max-width: 1450px !important;
        padding-top: 2.5rem;
        padding-bottom: 3rem;
    }

    [data-testid="stMetric"] {
        background: linear-gradient(145deg, #131F32, #172840);
        border: 1px solid #2B405A;
        border-radius: 16px;
        padding: 20px;
    }

    [data-testid="stMetricValue"] {
        color: #2DD4BF;
        font-weight: 700;
    }

    .stButton button {
        border-radius: 10px;
        font-weight: 600;
        min-height: 44px;
    }

    .stTabs [data-baseweb="tab-list"] {
        gap: 12px;
    }

    .stTabs [data-baseweb="tab"] {
        background: #131F32;
        border-radius: 10px 10px 0 0;
        padding: 12px 20px;
    }

    [data-testid="stSidebar"] {
        background: #0D1728;
        border-right: 1px solid #25334A;
    }

    [data-testid="stExpander"] {
        border: 1px solid #2B405A;
        border-radius: 12px;
    }

    h1 {
        color: #2DD4BF !important;
        font-weight: 800 !important;
    }
    </style>
    """, unsafe_allow_html=True)

    with st.sidebar:
        st.title("ReviewLens Pro")
        st.caption("AI-Powered Review Intelligence")
        st.divider()

        st.markdown("### Platform capabilities")
        st.write("Sentiment Classification")
        st.write("Explainable AI")
        st.write("Aspect-Based Analysis")
        st.write("Batch Review Analytics")
        st.write("Smart Insights")
        st.write("CSV Reporting")

        st.divider()
        st.markdown("### AI Technology")
        st.write("TF-IDF")
        st.write("Linear SVM")
        st.write("Ensemble Learning")
        st.write("Machine Learning")

        st.divider()
        st.success("Local inference ready")
        st.caption("Developed by Team Molotov")
        st.caption("AI Applications Project")
