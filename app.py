import streamlit as st
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.fft import fft, fftfreq

st.set_page_config(page_title="FreqOracle Vibration Analyzer", layout="wide")

st.title("⚙️ FreqOracle – Vibration & FFT Fault Analyzer")
st.write("Upload vibration time waveform or paste data to analyze frequency signatures and fault conditions.")

# -----------------------------
# INPUT SECTION
# -----------------------------
st.sidebar.header("Machine Data")

machine_name = st.sidebar.text_input("Machine Name", "Pump-01")
rpm = st.sidebar.number_input("RPM", value=1500)
n_balls = st.sidebar.number_input("Number of Rolling Elements", value=8)
ball_diameter_ratio = st.sidebar.number_input("Ball Diameter Ratio (d/D)", value=0.3)
contact_angle = st.sidebar.number_input("Contact Angle (deg)", value=0.0)

st.sidebar.header("Signal Input")

uploaded_file = st.sidebar.file_uploader("Upload CSV (time, amplitude)", type=["csv"])

sample_rate = st.sidebar.number_input("Sampling Rate (Hz)", value=5000)

# -----------------------------
# FAULT FREQUENCY CALCULATION
# -----------------------------
def calculate_bearing_freqs(rpm, n, d_ratio, theta):
    fr = rpm / 60

    BPFO = (n / 2) * fr * (1 - d_ratio * np.cos(np.radians(theta)))
    BPFI = (n / 2) * fr * (1 + d_ratio * np.cos(np.radians(theta)))
    BSF = (fr / 2) * (1 - (d_ratio * np.cos(np.radians(theta)))**2)
    FTF = (fr / 2) * (1 - d_ratio * np.cos(np.radians(theta)))

    return fr, BPFO, BPFI, BSF, FTF


fr, BPFO, BPFI, BSF, FTF = calculate_bearing_freqs(
    rpm, n_balls, ball_diameter_ratio, contact_angle
)

st.subheader("📌 Calculated Fault Frequencies (Hz)")
st.write({
    "1X (Shaft Frequency)": fr,
    "BPFO (Outer Race)": BPFO,
    "BPFI (Inner Race)": BPFI,
    "BSF (Ball Spin)": BSF,
    "FTF (Cage)": FTF
})

# -----------------------------
# LOAD DATA
# -----------------------------
if uploaded_file:
    df = pd.read_csv(uploaded_file)
    time = df.iloc[:, 0].values
    signal = df.iloc[:, 1].values

    st.subheader("📈 Time Waveform")
    fig1, ax1 = plt.subplots()
    ax1.plot(time, signal)
    ax1.set_xlabel("Time (s)")
    ax1.set_ylabel("Amplitude")
    st.pyplot(fig1)

    # -----------------------------
    # FFT ANALYSIS
    # -----------------------------
    N = len(signal)
    yf = fft(signal)
    xf = fftfreq(N, 1 / sample_rate)

    xf = xf[:N // 2]
    yf = np.abs(yf[:N // 2])

    st.subheader("📊 FFT Spectrum")
    fig2, ax2 = plt.subplots()
    ax2.plot(xf, yf)
    ax2.set_xlabel("Frequency (Hz)")
    ax2.set_ylabel("Amplitude")
    ax2.set_xlim(0, sample_rate / 2)
    st.pyplot(fig2)

    # -----------------------------
    # PEAK DETECTION
    # -----------------------------
    peak_idx = np.argsort(yf)[-10:]
    peak_freqs = xf[peak_idx]
    peak_vals = yf[peak_idx]

    st.subheader("🔍 Dominant Frequency Peaks")
    peaks_df = pd.DataFrame({
        "Frequency (Hz)": peak_freqs,
        "Amplitude": peak_vals
    }).sort_values(by="Amplitude", ascending=False)

    st.dataframe(peaks_df)

    # -----------------------------
    # FAULT MATCHING LOGIC
    # -----------------------------
    def match(freq, targets, tol=0.05):
        for name, tf in targets.items():
            if abs(freq - tf) / tf < tol:
                return name
        return None

    targets = {
        "1X (Imbalance/Misalignment)": fr,
        "BPFO (Outer Race Fault)": BPFO,
        "BPFI (Inner Race Fault)": BPFI,
        "BSF (Rolling Element Fault)": BSF,
        "FTF (Cage Fault)": FTF,
        "2X Harmonic": 2 * fr,
        "3X Harmonic": 3 * fr
    }

    findings = []

    for f in peak_freqs:
        result = match(f, targets)
        if result:
            findings.append(result)

    st.subheader("⚠️ Detected Fault Signatures")
    if findings:
        st.warning(list(set(findings)))
    else:
        st.success("No strong fault signatures matched within tolerance.")

    # -----------------------------
    # ISO 10816 STYLE ZONE (SIMPLIFIED)
    # -----------------------------
    rms = np.sqrt(np.mean(signal**2))

    if rms < 2:
        zone = "A (Good)"
        action = "No action required"
    elif rms < 4:
        zone = "B (Satisfactory)"
        action = "Monitor condition"
    elif rms < 7:
        zone = "C (Unsatisfactory)"
        action = "Plan maintenance"
    else:
        zone = "D (Unacceptable)"
        action = "IMMEDIATE SHUTDOWN"

    st.subheader("📏 ISO 10816 Severity Estimation")
    st.write(f"**Zone:** {zone}")
    st.write(f"**Recommended Action:** {action}")

else:
    st.info("Upload a CSV file with two columns: time and amplitude.")