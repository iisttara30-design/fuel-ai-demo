"""
app.py - Streamlit dashboard for the AI fuel heating system (simulation).

Install once:  py -m pip install streamlit pandas
Run:           py -m streamlit run app.py
(needs fuel_sim.py, train_ai.py and ai_setpoint.joblib in the same folder)
"""
import numpy as np
import pandas as pd
import joblib
import streamlit as st

from fuel_sim import FUELS, viscosity, HeaterPlant, PID
from train_ai import make_features, target_viscosity, T_SAFE_MAX

DT = 0.5
DURATION = 300
FAULT_TIME = 150.0

st.set_page_config(page_title="AI Fuel Heating System", layout="wide")


@st.cache_resource
def load_model():
    b = joblib.load("ai_setpoint.joblib")
    return b["model"], b["fuels"]


def simulate(fuel, rpm, load, t_amb, mode, fault, safety):
    model, fuels = load_model()
    plant = HeaterPlant(T0=t_amb, T_amb=t_amb, seed=0)
    rng2 = np.random.default_rng(100)
    pid = PID()
    flow = float(np.clip((rpm / 2000) * (load / 60), 0.3, 2.0))

    if mode == "AI + PID":
        x = make_features(np.array([fuels.index(fuel)]), np.array([float(rpm)]),
                          np.array([float(load)]), np.array([float(t_amb)]))
        target = float(np.clip(model.predict(x)[0], t_amb, T_SAFE_MAX))
    else:
        target = 100.0

    n = int(DURATION / DT)
    rows, sp, last_power = [], float(t_amb), 0.0
    energy, tripped, bad, trip_time = 0.0, False, 0, None
    for i in range(n):
        t = i * DT
        s1 = plant.step(last_power, DT, flow)
        s2 = plant.T + rng2.normal(0, 0.15)
        if fault and t >= FAULT_TIME:
            s1 = 25.0  # main sensor stuck low
        sp += float(np.clip(target - sp, -DT, DT))
        if safety and not tripped:
            bad = bad + 1 if abs(s1 - s2) > 8.0 else 0
            if bad >= 6 or s2 > T_SAFE_MAX + 10.0:
                tripped, trip_time = True, t
        power = 0.0 if tripped else pid.update(sp, s1, DT)
        last_power = power
        energy += power * plant.P_max * DT / 1000.0
        rows.append((t, plant.T, sp, float(viscosity(fuel, plant.T)), power))
    df = pd.DataFrame(rows, columns=["Time (s)", "Fuel temp (C)", "Setpoint (C)",
                                     "Viscosity (cSt)", "Heater power"]).set_index("Time (s)")
    return df, energy, target, tripped, trip_time


st.title("AI-Enabled Intelligent Fuel Injection Heating System")
st.caption("Simulation-validated prototype: AI setpoint + PID control + safety monitoring")

with st.sidebar:
    st.header("Operating conditions")
    fuel = st.selectbox("Fuel", list(FUELS), index=2)
    rpm = st.slider("Engine speed (rpm)", 1000, 3500, 2000, 100)
    load = st.slider("Engine load (%)", 10, 100, 60, 5)
    t_amb = st.slider("Ambient temperature (C)", 20, 40, 30)
    st.header("Controller")
    mode = st.radio("Mode", ["AI + PID", "Fixed 100 C (no AI)"])
    st.header("Safety test")
    fault = st.checkbox(f"Inject sensor failure at {FAULT_TIME:.0f} s")
    safety = st.checkbox("Safety layer ON", value=True)

df, energy, target, tripped, trip_time = simulate(fuel, rpm, load, t_amb, mode, fault, safety)
_, base_energy, _, _, _ = simulate(fuel, rpm, load, t_amb, "Fixed 100 C (no AI)", False, True)

final_visc = float(df["Viscosity (cSt)"].iloc[-1])
max_t = float(df["Fuel temp (C)"].max())

if tripped:
    st.error(f"SAFETY TRIP at {trip_time:.0f} s: sensor mismatch detected, heater switched OFF.")
elif max_t > T_SAFE_MAX + 10:
    st.error(f"DANGER: fuel reached {max_t:.0f} C (limit {T_SAFE_MAX:.0f} C). No safety layer active!")
else:
    st.success("System normal")

c1, c2, c3, c4 = st.columns(4)
c1.metric("Target temperature", f"{target:.0f} C")
c2.metric("Viscosity at end", f"{final_visc:.1f} cSt")
c3.metric("Max fuel temp", f"{max_t:.0f} C")
c4.metric("Heating energy", f"{energy:.1f} kJ",
          delta=f"{energy - base_energy:+.1f} kJ vs fixed 100 C", delta_color="inverse")

st.subheader("Fuel temperature")
st.line_chart(df[["Fuel temp (C)", "Setpoint (C)"]])
col1, col2 = st.columns(2)
with col1:
    st.subheader("Viscosity")
    st.line_chart(df[["Viscosity (cSt)"]])
with col2:
    st.subheader("Heater power")
    st.line_chart(df[["Heater power"]])

st.caption("Data is simulated. Viscosity values are approximate and should be replaced "
           "with lab measurements for the real fuel samples.")
