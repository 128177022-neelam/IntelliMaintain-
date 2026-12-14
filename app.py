from pathlib import Path
import streamlit as st
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px

from utils.preprocessing import load_and_clean_data, evenly_sample, SENSOR_COLUMNS
from utils.analysis import run_full_analysis

st.set_page_config(page_title="IntelliMaintain | Industrial Intelligence", page_icon="◈", layout="wide", initial_sidebar_state="expanded")

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Space+Grotesk:wght@500;600;700&display=swap');
:root { color-scheme: dark; }
html, body, [class*="css"] {font-family:'DM Sans',sans-serif;}
.stApp {background:#071321;color:#f4f7fb;}
[data-testid="stAppViewContainer"] {background:#071321;}
[data-testid="stSidebar"] {background:#101f32;border-right:1px solid #35506c;}
[data-testid="stSidebar"] > div:first-child {background:#101f32;}
[data-testid="stHeader"] {background:rgba(7,19,33,.98);}
[data-testid="stToolbar"] {right:1rem;}
.block-container {padding-top:1.8rem;padding-bottom:2.5rem;max-width:1500px;}
/* Global text contrast */
.stApp, .stApp p, .stApp li, .stApp label, .stApp span, .stApp div {color:inherit;}
.stMarkdown, .stMarkdown p, .stMarkdown li, [data-testid="stMarkdownContainer"] p {color:#e3ebf5;line-height:1.65;}
h1,h2,h3,h4 {font-family:'Space Grotesk',sans-serif;color:#ffffff !important;letter-spacing:-.02em;}
h1 {font-size:2.15rem !important;}
h2 {font-size:1.55rem !important;}
h3 {font-size:1.15rem !important;}
.eyebrow {color:#65c7ff !important;font-size:.78rem;font-weight:700;letter-spacing:.16em;text-transform:uppercase;}
.hero {background:linear-gradient(120deg,#163b5d,#142b43 60%,#17384c);border:1px solid #3c6688;border-radius:18px;padding:26px 30px;margin-bottom:22px;box-shadow:0 10px 28px rgba(0,0,0,.18);}
.hero h1 {margin:5px 0 8px;font-size:2.25rem !important;color:#fff !important;}
.hero p {color:#e0edf8 !important;margin:0;max-width:900px;font-size:1.02rem;}
.metric-card {background:#14263b;border:1px solid #35516d;border-radius:14px;padding:17px 19px;min-height:112px;}
.metric-label {color:#c3d3e4 !important;font-size:.8rem;text-transform:uppercase;letter-spacing:.08em;font-weight:600;}
.metric-value {font-family:'Space Grotesk';font-size:1.85rem;font-weight:700;color:#ffffff !important;margin-top:7px;}
.metric-note {color:#b7c8da !important;font-size:.8rem;margin-top:3px;}
.section-card {background:#14263b;border:1px solid #35516d;border-radius:14px;padding:19px;margin-bottom:12px;}
.small-muted, .stCaption, [data-testid="stCaptionContainer"] {color:#c1cfdf !important;font-size:.91rem;}
/* Sidebar navigation and controls */
[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p,
[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] strong,
[data-testid="stSidebar"] label,
[data-testid="stSidebar"] [data-testid="stWidgetLabel"],
[data-testid="stSidebar"] [data-testid="stRadio"] label,
[data-testid="stSidebar"] [data-testid="stCaptionContainer"] {color:#edf4fc !important;opacity:1 !important;}
[data-testid="stSidebar"] h2, [data-testid="stSidebar"] h3 {color:#ffffff !important;}
[data-testid="stSidebar"] [role="radiogroup"] {gap:5px;}
[data-testid="stSidebar"] [role="radiogroup"] label {background:#172b41;border:1px solid #2e4965;border-radius:9px;padding:8px 10px;margin:2px 0;}
[data-testid="stSidebar"] [role="radiogroup"] label:hover {background:#203c58;border-color:#5ab9f2;}
[data-testid="stSidebar"] [data-testid="stFileUploader"] section {background:#172b41;border:1px dashed #63809d;border-radius:10px;}
[data-testid="stSidebar"] [data-testid="stFileUploader"] section * {color:#edf4fc !important;}
[data-testid="stSidebar"] [data-testid="stSlider"] [data-testid="stTickBarMin"],
[data-testid="stSidebar"] [data-testid="stSlider"] [data-testid="stTickBarMax"] {color:#e5eef8 !important;}
/* Inputs, tabs, tables and buttons */
.stTextInput input, .stNumberInput input, .stSelectbox div[data-baseweb="select"],
.stMultiSelect div[data-baseweb="select"], .stDateInput input, .stTextArea textarea {background:#14263b !important;color:#fff !important;border-color:#496580 !important;}
.stButton>button, .stDownloadButton>button {background:#167fc2;color:#fff !important;border:1px solid #399bd8;border-radius:9px;font-weight:700;}
.stButton>button:hover, .stDownloadButton>button:hover {background:#2099df;border-color:#77caff;color:#fff !important;}
div[data-testid="stMetric"] {background:#14263b;border:1px solid #35516d;padding:15px;border-radius:12px;}
div[data-testid="stMetric"] label, div[data-testid="stMetric"] [data-testid="stMetricValue"], div[data-testid="stMetric"] [data-testid="stMetricDelta"] {color:#fff !important;}
.stTabs [data-baseweb="tab-list"] {gap:8px;}
.stTabs [data-baseweb="tab"] {background:#14263b;border:1px solid #35516d;border-radius:8px 8px 0 0;padding:10px 16px;color:#eaf2fb !important;}
.stTabs [aria-selected="true"] {background:#1c5278 !important;color:#fff !important;}
[data-testid="stDataFrame"] {border:1px solid #35516d;border-radius:10px;}
[data-testid="stAlert"] {border-radius:10px;}
hr {border-color:#35516d;}
</style>
""", unsafe_allow_html=True)

DEFAULT_DATA = Path(__file__).parent / "data" / "dataset_AI_PRO.csv"

@st.cache_data(show_spinner="Loading and validating sensor data…")
def load_data(file_bytes, default_path):
    if file_bytes is not None:
        import io
        return load_and_clean_data(io.BytesIO(file_bytes))
    return load_and_clean_data(default_path)

@st.cache_data(show_spinner="Running sensor estimation and anomaly models…")
def cached_analysis(df, contamination):
    return run_full_analysis(df, contamination)

def metric_card(label, value, note=""):
    st.markdown(f'<div class="metric-card"><div class="metric-label">{label}</div><div class="metric-value">{value}</div><div class="metric-note">{note}</div></div>', unsafe_allow_html=True)

def chart_layout(fig, height=360):
    fig.update_layout(template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                      height=height, margin=dict(l=12,r=12,t=42,b=12), font=dict(color="#c9d7e6"),
                      legend=dict(orientation="h",y=1.12,x=0))
    fig.update_xaxes(gridcolor="#203149", zerolinecolor="#203149")
    fig.update_yaxes(gridcolor="#203149", zerolinecolor="#203149")
    return fig

with st.sidebar:
    st.markdown("## ◈ IntelliMaintain")
    st.caption("INDUSTRIAL INTELLIGENCE PLATFORM")
    page = st.radio("WORKSPACE", ["Project overview", "Overview", "Sensor monitoring", "Kalman laboratory", "Anomaly centre", "Model performance", "Alerts & reports", "Data & settings"], label_visibility="visible")
    st.divider()
    st.markdown("**DATA SOURCE**")
    uploaded = st.file_uploader("Upload sensor CSV", type=["csv"])
    sample_size = st.select_slider("Rows for interactive analysis", options=[5000,10000,20000,30000,50000], value=10000)
    contamination = st.slider("Isolation Forest sensitivity", 0.005, 0.10, 0.01, 0.005, help="Expected outlier fraction used to calibrate the Isolation Forest threshold; not a measured failure rate.")
    run = st.button("Run analysis", type="primary", use_container_width=True)
    st.caption("Research prototype · anomaly warnings are not confirmed failures")

if uploaded is None and not DEFAULT_DATA.exists():
    st.markdown('<div class="hero"><div class="eyebrow">Industrial monitoring</div><h1>IntelliMaintain</h1><p>Upload a compatible sensor CSV to begin monitoring.</p></div>', unsafe_allow_html=True)
    st.stop()
try:
    raw = load_data(uploaded.getvalue() if uploaded else None, str(DEFAULT_DATA))
except Exception as e:
    st.error(f"Dataset could not be loaded: {e}")
    st.stop()

sample = evenly_sample(raw, sample_size)
if run:
    st.session_state.pop("analysis", None)
    st.session_state["analysis"] = cached_analysis(sample, contamination)
if page == "Project overview":
    st.markdown('<div class="hero"><div class="eyebrow">RESEARCH PROJECT · PROJECT BRIEF</div><h1>IntelliMaintain</h1><p>Early Machine Fault Detection Using an Adaptive Kalman Filter and Anomaly Detection</p></div>', unsafe_allow_html=True)
    st.markdown("## Abstract")
    st.write("Industrial machines generate continuous sensor readings that can contain noise, fluctuations and unusual patterns. Identifying these patterns early can help maintenance teams decide when an observation deserves closer inspection. IntelliMaintain is a research prototype that analyses industrial time-series sensor data using Kalman-filter-based signal estimation and unsupervised anomaly detection. It compares a Standard Kalman Filter with an Adaptive Kalman Filter, then examines unusual behaviour through residual analysis, Isolation Forest and an MLP-based reconstruction model. The application brings these outputs together in an interactive dashboard so users can explore sensor trends, compare estimation errors and review anomaly evidence. The current dataset does not provide verified machine-failure labels; therefore, the system highlights unusual sensor behaviour for investigation rather than confirming failures or predicting an exact failure time.")
    st.markdown("## Problem statement")
    st.write("Raw industrial sensor readings may be noisy and may include patterns that differ from the surrounding behaviour. Reviewing large volumes of readings manually can make unusual observations difficult to identify. This project explores whether signal estimation and complementary unsupervised detection methods can help surface those observations in a clear, reviewable way.")
    st.markdown("## Purpose and objectives")
    st.markdown("""
- Prepare and inspect timestamped industrial sensor data.
- Estimate sensor behaviour using Standard and Adaptive Kalman Filters.
- Compare the filters using MAE and RMSE.
- Identify unusual observations using residual thresholds, Isolation Forest and reconstruction error.
- Combine model signals into evidence levels to prioritise engineering review.
- Present the analysis through an interactive monitoring application.
""")
    st.markdown("## Methodology")
    steps = st.columns(4)
    for col, title, desc in zip(steps, ["01 · Prepare", "02 · Estimate", "03 · Detect", "04 · Review"], ["Clean timestamps and sensor values; inspect trends.", "Apply Standard and Adaptive Kalman Filters to estimate sensor signals.", "Use residual analysis, Isolation Forest and MLP reconstruction error.", "Summarise model evidence and inspect flagged time points."]):
        with col:
            st.markdown(f'<div class="section-card"><h3>{title}</h3><p class="small-muted">{desc}</p></div>', unsafe_allow_html=True)
    st.markdown("## Dataset and scope")
    d1,d2,d3=st.columns(3)
    with d1: metric_card("Cleaned records", f"{len(raw):,}", "Rows available in the source dataset")
    with d2: metric_card("Sensor variables", str(len(SENSOR_COLUMNS)), "Selected for interactive analysis")
    with d3: metric_card("Time coverage", f"{(raw.timestamp.max()-raw.timestamp.min()).days} days", "From first to last valid timestamp")
    st.caption("Primary sensors shown in this prototype: " + ", ".join(SENSOR_COLUMNS))
    st.markdown("## Results and interpretation")
    if "analysis" in st.session_state:
        project_out = st.session_state["analysis"]
        project_df = project_out["data"]
        project_results = project_out["sensor_results"]
        r1,r2,r3=st.columns(3)
        with r1: metric_card("Rows analysed", f"{len(project_df):,}", "Current interactive sample")
        with r2: metric_card("Anomaly evidence", f"{int((project_df.Warning_Level != 'Normal').sum()):,}", "Observations with at least one evidence signal")
        with r3: metric_card("Sensors compared", str(len(project_results)), "Filter metrics calculated")
        comparison=[]
        for sensor_name, sensor_result in project_results.items():
            comparison.append({"Sensor":sensor_name,"Standard Kalman MAE":sensor_result["standard_metrics"]["MAE"],"Adaptive Kalman MAE":sensor_result["adaptive_metrics"]["MAE"],"Standard Kalman RMSE":sensor_result["standard_metrics"]["RMSE"],"Adaptive Kalman RMSE":sensor_result["adaptive_metrics"]["RMSE"]})
        st.dataframe(pd.DataFrame(comparison), use_container_width=True, hide_index=True)
        st.write("Interpretation: these metrics describe how closely each filter estimates the observed sensor readings. Anomaly evidence indicates unusual patterns relative to model thresholds. Neither result alone establishes a confirmed machine fault.")
    else:
        st.info("Run the analysis from the sidebar to populate this section with the current sample's filter metrics and anomaly-evidence counts.")
    st.markdown("## Limitations and future scope")
    st.write("This dataset currently has no confirmed failure labels or maintenance-event annotations. Consequently, this prototype cannot validate failure-prediction accuracy, provide a calibrated probability of failure, estimate remaining useful life, or identify a guaranteed failure date. The reconstruction model is an MLP-based reconstruction model rather than a deep Keras Autoencoder. Future work should validate alerts against maintenance records, investigate temporal persistence, test on additional machines and operating conditions, and evaluate labelled fault data when available.")
    st.caption("IntelliMaintain is a research prototype. Alerts are decision-support signals and require engineering verification.")
    st.stop()

if "analysis" not in st.session_state:
    st.markdown('<div class="hero"><div class="eyebrow">Predictive maintenance research platform</div><h1>Understand machine behaviour. Detect unusual patterns earlier.</h1><p>IntelliMaintain combines adaptive signal estimation and unsupervised anomaly detection to help engineers investigate abnormal industrial sensor behaviour.</p></div>', unsafe_allow_html=True)
    a,b,c,d=st.columns(4)
    with a: metric_card("Dataset records", f"{len(raw):,}", "After basic timestamp and sensor cleaning")
    with b: metric_card("Sensors selected", str(len(SENSOR_COLUMNS)), "TP2 · Oil temperature · Motor current")
    with c: metric_card("Time coverage", f"{(raw.timestamp.max()-raw.timestamp.min()).days} days", "Chronological dataset span")
    with d: metric_card("Analysis status", "Ready", "Run analysis to calculate results")
    st.info("Choose **Run analysis** in the sidebar. The first run trains the anomaly models and may take a few minutes.")
    st.subheader("What this platform analyses")
    x,y,z=st.columns(3)
    x.markdown("**01 · Estimate**\n\nStandard and Adaptive Kalman Filters estimate the underlying sensor signal and help reduce measurement noise.")
    y.markdown("**02 · Detect**\n\nResidual analysis, Isolation Forest and an MLP reconstruction model identify unusual sensor behaviour.")
    z.markdown("**03 · Warn**\n\nA persistence-oriented evidence summary helps prioritise observations for engineering review.")
    st.stop()

out=st.session_state["analysis"]
df=out["data"]
results=out["sensor_results"]
ao=out["anomaly_output"]
normal=int((df.Warning_Level=="Normal").sum()); watch=int((df.Warning_Level=="Watch").sum()); warning=int((df.Warning_Level=="Warning").sum()); critical=int((df.Warning_Level=="Critical").sum())

if page == "Overview":
    st.markdown('<div class="eyebrow">MONITORING WORKSPACE</div><h1>Machine overview</h1><p class="small-muted">A concise view of the selected sensor sample and the latest analysis.</p>',unsafe_allow_html=True)
    cols=st.columns(4)
    for col,(label,val,note) in zip(cols,[("Rows analysed",f"{len(df):,}","Chronologically sampled"),("Normal observations",f"{normal:,}","No combined anomaly flags"),("Watch / warning",f"{watch+warning:,}","One or two detection signals"),("Critical evidence",f"{critical:,}","All three detection groups flagged")]):
        with col: metric_card(label,val,note)
    st.subheader("Monitoring status")
    status="Critical evidence present" if critical else "Warnings present" if warning else "Watch observations present" if watch else "No combined flags in this sample"
    st.info(f"**{status}.** These levels summarise model evidence only; they do not establish a confirmed machine fault.")
    l,r=st.columns([1.4,1])
    with l:
        fig=px.line(df,x="timestamp",y="TP2",title="TP2 · pressure behaviour")
        st.plotly_chart(chart_layout(fig),use_container_width=True)
    with r:
        counts=df.Warning_Level.value_counts().reindex(["Normal","Watch","Warning","Critical"],fill_value=0).rename_axis("Status").reset_index(name="Observations")
        fig=px.bar(counts,x="Status",y="Observations",title="Evidence summary")
        st.plotly_chart(chart_layout(fig),use_container_width=True)
    st.subheader("Sensor status snapshot")
    for s in SENSOR_COLUMNS:
        flagged=int(results[s]["adaptive_flags"].sum())
        st.write(f"**{s}** · {flagged:,} residual flags · MAE {results[s]['adaptive_metrics']['MAE']:.4f}")

elif page == "Sensor monitoring":
    st.markdown("# Sensor monitoring")
    st.caption("Explore measured sensor behaviour over time. Select a sensor to inspect its signal.")
    sensor=st.selectbox("Sensor",SENSOR_COLUMNS)
    fig=go.Figure(); fig.add_trace(go.Scatter(x=df.timestamp,y=df[sensor],name="Measured reading",mode="lines",line=dict(color="#45b5ff",width=1.4)))
    flags=results[sensor]["adaptive_flags"]
    if flags.any(): fig.add_trace(go.Scatter(x=df.loc[flags,"timestamp"],y=df.loc[flags,sensor],name="Residual flag",mode="markers",marker=dict(color="#ffb454",size=6)))
    fig.update_layout(title=f"{sensor} · observed readings",xaxis_title="Timestamp",yaxis_title="Sensor value")
    st.plotly_chart(chart_layout(fig,470),use_container_width=True)
    m1,m2,m3=st.columns(3)
    m1.metric("Mean",f"{df[sensor].mean():.4f}");m2.metric("Standard deviation",f"{df[sensor].std():.4f}");m3.metric("Residual flags",f"{int(flags.sum()):,}")
    st.caption("Flagged points are statistical deviations from the adaptive estimate, not verified equipment faults.")

elif page == "Kalman laboratory":
    st.markdown("# Kalman filter laboratory")
    st.caption("Compare fixed-noise and adaptive-noise signal estimation.")
    sensor=st.selectbox("Sensor for comparison",SENSOR_COLUMNS,key="kf_sensor")
    r=results[sensor]
    fig=go.Figure()
    fig.add_trace(go.Scatter(x=df.timestamp,y=r["actual"],name="Observed",opacity=.55,line=dict(color="#8b9bb0",width=1)))
    fig.add_trace(go.Scatter(x=df.timestamp,y=r["standard_estimate"],name="Standard Kalman",line=dict(color="#43a6ff",width=2)))
    fig.add_trace(go.Scatter(x=df.timestamp,y=r["adaptive_estimate"],name="Adaptive Kalman",line=dict(color="#45d6b0",width=2)))
    fig.update_layout(title=f"Observed vs estimated · {sensor}",xaxis_title="Timestamp",yaxis_title="Sensor value")
    st.plotly_chart(chart_layout(fig,450),use_container_width=True)
    a,b=st.columns(2)
    with a: st.metric("Standard Kalman MAE",f"{r['standard_metrics']['MAE']:.5f}"); st.metric("Standard Kalman RMSE",f"{r['standard_metrics']['RMSE']:.5f}")
    with b: st.metric("Adaptive Kalman MAE",f"{r['adaptive_metrics']['MAE']:.5f}"); st.metric("Adaptive Kalman RMSE",f"{r['adaptive_metrics']['RMSE']:.5f}")
    fig=go.Figure();fig.add_trace(go.Scatter(x=df.timestamp,y=r["standard_residual"],name="Standard residual"));fig.add_trace(go.Scatter(x=df.timestamp,y=r["adaptive_residual"],name="Adaptive residual"));fig.update_layout(title="Residual comparison",xaxis_title="Timestamp",yaxis_title="Observed − estimated")
    st.plotly_chart(chart_layout(fig,330),use_container_width=True)
    st.info("A lower MAE/RMSE indicates closer reconstruction of the observed signal. It does not by itself prove better fault detection.")

elif page == "Anomaly centre":
    st.markdown("# Anomaly detection centre")
    st.caption("Three independent evidence groups are shown separately to support investigation.")
    c1,c2,c3=st.columns(3)
    c1.metric("Isolation Forest flags",f"{int(df.IsolationForest_Anomaly.sum()):,}")
    c2.metric("Reconstruction flags",f"{int(df.Autoencoder_Anomaly.sum()):,}")
    c3.metric("Residual flags",f"{int(df.Residual_Anomaly.sum()):,}")
    fig=go.Figure();fig.add_trace(go.Scatter(x=df.timestamp,y=ao["reconstruction_error"],name="Reconstruction error",line=dict(color="#45b5ff")));fig.add_hline(y=ao["autoencoder_threshold"],line_dash="dash",line_color="#ffb454",annotation_text="Calibration threshold");fig.update_layout(title="Autoencoder-style reconstruction error",xaxis_title="Timestamp",yaxis_title="Mean squared error")
    st.plotly_chart(chart_layout(fig,390),use_container_width=True)
    st.write(f"Calibration period: {ao['calibration_rows']:,} rows · Test period: {ao['test_rows']:,} rows")
    method=st.multiselect("Evidence to display",["IsolationForest_Anomaly","Autoencoder_Anomaly","Residual_Anomaly"],default=["IsolationForest_Anomaly","Autoencoder_Anomaly","Residual_Anomaly"])
    view=df.loc[df[method].any(axis=1),["timestamp",*SENSOR_COLUMNS,*method,"Warning_Level"]].head(1000)
    st.dataframe(view,use_container_width=True,hide_index=True)
    st.warning("An anomaly is an unusual pattern relative to the model's reference data. It is not a confirmed machine failure.")

elif page == "Model performance":
    st.markdown("# Model performance")
    rows=[]
    for s,r in results.items():
        rows += [{"Sensor":s,"Filter":"Standard Kalman",**r["standard_metrics"]},{"Sensor":s,"Filter":"Adaptive Kalman",**r["adaptive_metrics"]}]
    metrics=pd.DataFrame(rows)
    st.dataframe(metrics,use_container_width=True,hide_index=True)
    fig=px.bar(metrics,x="Sensor",y="MAE",color="Filter",barmode="group",title="Estimation MAE comparison")
    st.plotly_chart(chart_layout(fig),use_container_width=True)
    st.markdown("### Experimental design")
    st.write("The anomaly models use chronological training and calibration periods. The calibration threshold is estimated separately from model fitting. The final portion is treated as a later evaluation period, but without labelled fault events, supervised detection metrics such as precision, recall and F1 cannot be reported.")
    st.write("**Research caution:** the Autoencoder is currently an MLP-based reconstruction model, not a deep-learning Keras Autoencoder. The dataset's first chronological segment is not guaranteed to represent healthy operation.")

elif page == "Alerts & reports":
    st.markdown("# Alerts and reports")
    st.caption("Review observations prioritised by the number of independent detection groups that flagged them.")
    alerts=df[df.Warning_Level!="Normal"][["timestamp",*SENSOR_COLUMNS,"Anomaly_Evidence_Count","Warning_Level"]].copy()
    st.dataframe(alerts.head(2000),use_container_width=True,hide_index=True)
    st.download_button("Download alert history (CSV)",alerts.to_csv(index=False).encode(),"intellimaintain_alerts.csv","text/csv")
    st.download_button("Download analysed sample (CSV)",df.to_csv(index=False).encode(),"intellimaintain_analysis.csv","text/csv")
    st.info("Suggested action: review the affected sensor trend, verify sensor integrity and consult maintenance records before concluding that a fault exists.")

elif page == "Data & settings":
    st.markdown("# Data and settings")
    a,b,c=st.columns(3);a.metric("Cleaned source rows",f"{len(raw):,}");b.metric("Rows analysed",f"{len(df):,}");c.metric("Columns",str(len(raw.columns)))
    st.write(f"**Time coverage:** {raw.timestamp.min()} → {raw.timestamp.max()}")
    st.write("**Primary sensors:** "+", ".join(SENSOR_COLUMNS))
    st.subheader("Cleaned data preview")
    st.dataframe(sample.head(500),use_container_width=True)
    st.download_button("Download cleaned sample",sample.to_csv(index=False).encode(),"intellimaintain_cleaned_sample.csv","text/csv")
    st.caption("The interactive sample is selected chronologically for speed. Research conclusions should be reproduced using a documented full-data evaluation.")

st.divider()
st.caption("INTELLIMAINTAIN · Research prototype · Model-generated anomaly evidence requires engineering review and validation against maintenance records.")
