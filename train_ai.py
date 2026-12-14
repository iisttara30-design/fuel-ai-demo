"""
train_ai.py - AI setpoint predictor for the fuel heating system.

Run:  py train_ai.py     (fuel_sim.py must be in the same folder)

Idea: for every operating condition (fuel, engine speed, load, ambient temp)
there is a best fuel temperature: hot enough for good viscosity, but not wasting
energy and never above a safe limit. We find that best temperature by search
(slow), then train a neural network to predict it instantly (fast, runs on a
small controller). The PID in fuel_sim.py then tracks the AI's setpoint.

NOTE: data is simulated. Say "simulation-validated prototype" in your pitch.
"""
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPRegressor
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import mean_absolute_error, r2_score
import joblib

from fuel_sim import FUELS, viscosity

FUEL_LIST = list(FUELS)
T_SAFE_MAX = 110.0          # safety cap (deg C) - tune for your heater/fuel
W_VISC, W_ENERGY = 40.0, 1.0  # cost weights: viscosity error vs heating energy


def target_viscosity(rpm, load):
    """Higher speed/load -> want finer spray -> lower viscosity (cSt)."""
    rpm_n = (rpm - 1000) / 2500.0
    load_n = load / 100.0
    return 7.0 - 1.5 * rpm_n - 1.0 * load_n


def best_setpoint(fuel, rpm, load, t_amb):
    """Search the temperature with the lowest total cost."""
    temps = np.arange(t_amb, T_SAFE_MAX + 0.5, 0.5)
    v_t = target_viscosity(rpm, load)
    visc = viscosity(fuel, temps)
    # penalise being too viscous (poor spray); small penalty if thinner than needed
    err = np.where(visc > v_t, (visc - v_t) / v_t, 0.3 * (v_t - visc) / v_t)
    energy = (temps - t_amb) / 100.0 * (1 + load / 100.0)
    cost = W_VISC * err ** 2 + W_ENERGY * energy
    i = np.argmin(cost)
    return temps[i], cost[i]


def cost_at(fuel, rpm, load, t_amb, temp):
    v_t = target_viscosity(rpm, load)
    visc = float(viscosity(fuel, temp))
    err = (visc - v_t) / v_t if visc > v_t else 0.3 * (v_t - visc) / v_t
    energy = (temp - t_amb) / 100.0 * (1 + load / 100.0)
    return W_VISC * err ** 2 + W_ENERGY * energy


def make_features(fuel_idx, rpm, load, t_amb):
    onehot = np.eye(len(FUEL_LIST))[fuel_idx]
    return np.column_stack([onehot, rpm, load, t_amb])


def generate_dataset(n=4000, seed=1):
    rng = np.random.default_rng(seed)
    fuel_idx = rng.integers(0, len(FUEL_LIST), n)
    rpm = rng.uniform(1000, 3500, n)
    load = rng.uniform(10, 100, n)
    t_amb = rng.uniform(20, 40, n)
    y = np.array([best_setpoint(FUEL_LIST[f], r, l, a)[0]
                  for f, r, l, a in zip(fuel_idx, rpm, load, t_amb)])
    return fuel_idx, rpm, load, t_amb, y


if __name__ == "__main__":
    print("Generating simulated dataset (takes a few seconds)...")
    fuel_idx, rpm, load, t_amb, y = generate_dataset()
    X = make_features(fuel_idx, rpm, load, t_amb)
    idx = np.arange(len(y))
    tr, te = train_test_split(idx, test_size=0.2, random_state=0)

    models = {
        "Neural network (MLP)": make_pipeline(
            StandardScaler(),
            MLPRegressor(hidden_layer_sizes=(64, 32), max_iter=1500,
                         random_state=0)),
        "Gradient boosting": GradientBoostingRegressor(random_state=0),
    }

    best_name, best_mae = None, 1e9
    for name, m in models.items():
        m.fit(X[tr], y[tr])
        pred = m.predict(X[te])
        mae = mean_absolute_error(y[te], pred)
        print(f"{name:22s} MAE = {mae:5.2f} C   R2 = {r2_score(y[te], pred):.3f}")
        if mae < best_mae:
            best_name, best_mae = name, mae

    # Use the neural network as the main model (for the project story)
    nn = models["Neural network (MLP)"]
    pred_te = nn.predict(X[te])

    # Compare average cost: fixed 100C vs AI setpoint vs true optimum
    c_fixed, c_ai, c_opt = [], [], []
    for k, p in zip(te, pred_te):
        f = FUEL_LIST[fuel_idx[k]]
        c_fixed.append(cost_at(f, rpm[k], load[k], t_amb[k], 100.0))
        c_ai.append(cost_at(f, rpm[k], load[k], t_amb[k], float(np.clip(p, t_amb[k], T_SAFE_MAX))))
        c_opt.append(cost_at(f, rpm[k], load[k], t_amb[k], y[k]))
    print("\nAverage cost on test data (lower is better)")
    print(f"  Fixed 100 C heating : {np.mean(c_fixed):.3f}")
    print(f"  AI setpoint (NN)    : {np.mean(c_ai):.3f}")
    print(f"  True optimum        : {np.mean(c_opt):.3f}")
    print(f"  AI improvement over fixed: {100*(1-np.mean(c_ai)/np.mean(c_fixed)):.1f} %")

    print("\nExample predictions (rpm=2000, load=60, ambient=30 C)")
    for i, f in enumerate(FUEL_LIST):
        x = make_features(np.array([i]), np.array([2000.0]), np.array([60.0]), np.array([30.0]))
        sp = float(np.clip(nn.predict(x)[0], 30, T_SAFE_MAX))
        print(f"  {f:14s} -> setpoint {sp:5.1f} C  (viscosity {float(viscosity(f, sp)):.1f} cSt)")

    joblib.dump({"model": nn, "fuels": FUEL_LIST, "t_safe_max": T_SAFE_MAX},
                "ai_setpoint.joblib")
    print("\nSaved model: ai_setpoint.joblib")

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        plt.figure(figsize=(5, 5))
        plt.scatter(y[te], pred_te, s=6, alpha=0.5)
        lim = [min(y[te].min(), pred_te.min()), max(y[te].max(), pred_te.max())]
        plt.plot(lim, lim, "r--", label="perfect")
        plt.xlabel("True best temperature (C)"); plt.ylabel("AI predicted (C)")
        plt.title("AI setpoint prediction"); plt.legend(); plt.tight_layout()
        plt.savefig("ai_prediction_plot.png", dpi=120)
        print("Saved plot: ai_prediction_plot.png")
    except ImportError:
        pass
