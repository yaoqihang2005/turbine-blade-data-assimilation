from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path(__file__).parent / "dataset" / "Blade_temperature_dataset_20260916"
OUT = Path(__file__).parent / "figures"


def main() -> None:
    OUT.mkdir(exist_ok=True)
    conditions = pd.read_csv(ROOT / "conditions.csv")
    condition = conditions.iloc[2]
    cfd = pd.read_csv(ROOT / condition["cfd_surface_csv"])
    image = np.loadtxt(ROOT / condition["mslf_file"], delimiter=",")
    landmarks = pd.read_csv(ROOT / "MSLF" / "landmarks.csv")
    tc = pd.read_csv(ROOT / "TC" / "temperatures.csv")
    tc = tc[tc["case_name"] == condition["case_name"]]

    fig, axes = plt.subplots(1, 3, figsize=(15, 5), constrained_layout=True)
    im = axes[0].imshow(image, origin="upper", cmap="inferno")
    axes[0].scatter(landmarks["u_px"], landmarks["v_px"], facecolors="none", edgecolors="cyan", s=80)
    for _, p in landmarks.iterrows():
        axes[0].text(p.u_px + 5, p.v_px, str(int(p.point_id)), color="cyan", fontsize=9)
    axes[0].set_title("MSLF temperature map and landmarks")
    axes[0].set_xlabel("u (pixel)")
    axes[0].set_ylabel("v (pixel)")
    fig.colorbar(im, ax=axes[0], label="Temperature (deg C)")

    for surface, marker in [("PS", "."), ("SS", ".")]:
        part = cfd[cfd["surface"] == surface].iloc[::30]
        sc = axes[1].scatter(
            part["x_m"] * 1000,
            part["z_m"] * 1000,
            c=part["temperature_K"] - 273.15,
            s=3,
            marker=marker,
            cmap="inferno",
            label=surface,
        )
    axes[1].scatter(tc["x_m"] * 1000, tc["z_m"] * 1000, c="cyan", edgecolors="black", s=25, label="TC")
    axes[1].set_title("CFD surface field and TC positions")
    axes[1].set_xlabel("x (mm)")
    axes[1].set_ylabel("z (mm)")
    axes[1].legend()
    fig.colorbar(sc, ax=axes[1], label="Temperature (deg C)")

    grouped = []
    for _, row in conditions.sort_values("recorded_coolant_mass_flow_g_s").iterrows():
        case_tc = pd.read_csv(ROOT / "TC" / "temperatures.csv")
        case_tc = case_tc[case_tc["case_name"] == row["case_name"]]
        grouped.append((row["recorded_coolant_mass_flow_g_s"], case_tc["temperature_C"].mean()))
    flow, temp = np.array(grouped).T
    axes[2].plot(flow, temp, "o-", color="#1f4e79", linewidth=2)
    axes[2].set_title("Mean TC temperature vs coolant flow")
    axes[2].set_xlabel("Recorded coolant mass flow (g/s)")
    axes[2].set_ylabel("Mean TC temperature (deg C)")
    axes[2].grid(alpha=0.25)

    fig.savefig(OUT / "dataset_overview.png", dpi=180)


if __name__ == "__main__":
    main()
