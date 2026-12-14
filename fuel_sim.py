"""
Fuel heating simulator: viscosity model + heater plant + PID controller.
Base for the AI-enabled fuel injection heating project (AI part).

NOTE: Viscosity reference values are approximate literature-style numbers.
Replace them with your lab / datasheet values before the final demo.
"""
import numpy as np

# ---------------------------------------------------------------- viscosity
# Kinematic viscosity (cSt) at 40 C and 100 C (approximate). Andrade form:
#   v(T) = A * exp(B / T_kelvin)
FUELS = {
    "diesel":        {"v40": 3.0,  "v100": 1.2},
    "biodiesel":     {"v40": 4.5,  "v100": 1.5},
    "sunflower_oil": {"v40": 33.0, "v100": 8.0},
    "used_cooking":  {"v40": 40.0, "v100": 9.0},
}


def _andrade_params(fuel):
    f = FUELS[fuel]
    t1, t2 = 40 + 273.15, 100 + 273.15
    B = np.log(f["v40"] / f["v100"]) / (1 / t1 - 1 / t2)
    A = f["v40"] / np.exp(B / t1)
    return A, B


def viscosity(fuel, temp_c):
    """Kinematic viscosity in cSt at temp_c (deg C)."""
    A, B = _andrade_params(fuel)
    return A * np.exp(B / (np.asarray(temp_c) + 273.15))


def temp_for_viscosity(fuel, target_cst):
    """Temperature (deg C) that gives the target viscosity (inverse Andrade)."""
    A, B = _andrade_params(fuel)
    return B / np.log(target_cst / A) - 273.15


# ------------------------------------------------------------------- plant
class HeaterPlant:
    """First-order thermal model of the fuel near the injector heater.
    C * dT/dt = P_heater - k_loss*(T - T_amb) - k_flow*(T - T_in)
    """

    def __init__(self, T0=30.0, T_amb=30.0, C=120.0, k_loss=0.6,
                 k_flow=0.8, P_max=250.0, noise=0.15, seed=0):
        self.T, self.T_amb, self.T_in = T0, T_amb, T0
        self.C, self.k_loss, self.k_flow = C, k_loss, k_flow
        self.P_max, self.noise = P_max, noise
        self.rng = np.random.default_rng(seed)

    def step(self, power_frac, dt, flow_scale=1.0):
        P = np.clip(power_frac, 0, 1) * self.P_max
        dT = (P - self.k_loss * (self.T - self.T_amb)
              - self.k_flow * flow_scale * (self.T - self.T_in)) / self.C
        self.T += dT * dt
        return self.T + self.rng.normal(0, self.noise)  # noisy sensor reading


# -------------------------------------------------------------- controllers
class PID:
    def __init__(self, kp=0.08, ki=0.004, kd=0.0, out_min=0.0, out_max=1.0):
        self.kp, self.ki, self.kd = kp, ki, kd
        self.out_min, self.out_max = out_min, out_max
        self.i, self.prev = 0.0, None

    def update(self, setpoint, measured, dt):
        err = setpoint - measured
        d = 0.0 if self.prev is None else (err - self.prev) / dt
        self.prev = err
        u = self.kp * err + self.ki * self.i + self.kd * d
        if self.out_min < u < self.out_max:  # anti-windup
            self.i += err * dt
        return float(np.clip(u, self.out_min, self.out_max))


class Thermostat:
    """Baseline: simple on/off control at a fixed temperature (no AI)."""

    def __init__(self, band=2.0):
        self.band, self.on = band, False

    def update(self, setpoint, measured, dt):
        if measured < setpoint - self.band:
            self.on = True
        elif measured > setpoint + self.band:
            self.on = False
        return 1.0 if self.on else 0.0


# --------------------------------------------------------------- simulation
def run(fuel, controller, setpoint_fn, duration=300, dt=0.5, flow_fn=None):
    plant = HeaterPlant()
    n = int(duration / dt)
    log = {k: np.zeros(n) for k in ("t", "T", "visc", "power", "sp")}
    energy_j = 0.0
    for i in range(n):
        t = i * dt
        sp = setpoint_fn(t)
        flow = flow_fn(t) if flow_fn else 1.0
        measured = plant.step(log["power"][i - 1] if i else 0.0, dt, flow)
        u = controller.update(sp, measured, dt)
        log["power"][i] = u
        log["t"][i], log["T"][i], log["sp"][i] = t, plant.T, sp
        log["visc"][i] = viscosity(fuel, plant.T)
        energy_j += u * plant.P_max * dt
    log["energy_kj"] = energy_j / 1000
    return log


def summarize(log, target_cst, tol=0.5):
    ok = np.abs(log["visc"] - target_cst) < tol
    reached = log["t"][np.argmax(ok)] if ok.any() else float("nan")
    return reached, log["energy_kj"], log["T"].max()


if __name__ == "__main__":
    TARGET_CST = 5.0
    print("Fuel viscosity (cSt) at 30/60/90 C")
    for f in FUELS:
        print(f"  {f:14s}", np.round(viscosity(f, [30, 60, 90]), 1),
              f"-> needs {temp_for_viscosity(f, TARGET_CST):.0f} C for {TARGET_CST} cSt")

    print("\nController comparison (target viscosity = 5 cSt)")
    print(f"{'fuel':14s}{'controller':22s}{'reach(s)':>9s}{'energy(kJ)':>12s}{'maxT(C)':>9s}")
    for fuel in ("sunflower_oil", "used_cooking"):
        sp_smart = float(temp_for_viscosity(fuel, TARGET_CST))
        for name, ctrl, sp in (
            ("on/off fixed 100C", Thermostat(), 100.0),
            ("PID viscosity-target", PID(), sp_smart),
        ):
            lg = run(fuel, ctrl, lambda t, s=sp: s)
            r, e, mt = summarize(lg, TARGET_CST)
            print(f"{fuel:14s}{name:22s}{r:9.1f}{e:12.1f}{mt:9.1f}")

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fuel = "sunflower_oil"
        sp = float(temp_for_viscosity(fuel, TARGET_CST))
        lg = run(fuel, PID(), lambda t: sp)
        fig, ax = plt.subplots(3, 1, figsize=(7, 8), sharex=True)
        ax[0].plot(lg["t"], lg["T"], label="fuel temp"); ax[0].plot(lg["t"], lg["sp"], "--", label="setpoint")
        ax[0].set_ylabel("Temp (C)"); ax[0].legend()
        ax[1].plot(lg["t"], lg["visc"]); ax[1].axhline(TARGET_CST, ls="--", c="g")
        ax[1].set_ylabel("Viscosity (cSt)"); ax[1].set_ylim(0, 40)
        ax[2].plot(lg["t"], lg["power"]); ax[2].set_ylabel("Heater power (0-1)"); ax[2].set_xlabel("Time (s)")
        plt.tight_layout(); plt.savefig("fuel_sim_plot.png", dpi=120)
        print("\nSaved plot: fuel_sim_plot.png")
    except ImportError:
        print("\n(matplotlib not installed, skipped plot)")
