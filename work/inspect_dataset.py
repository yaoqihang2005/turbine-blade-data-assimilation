from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).parent / "dataset" / "Blade_temperature_dataset_20260916"


def main() -> None:
    conditions = pd.read_csv(ROOT / "conditions.csv")
    tc_all = pd.read_csv(ROOT / "TC" / "temperatures.csv")
    landmarks = pd.read_csv(ROOT / "MSLF" / "landmarks.csv")

    print("CONDITIONS")
    print(conditions.to_string(index=False))
    print("\nLANDMARKS")
    print(landmarks.to_string(index=False))

    rows = []
    for _, condition in conditions.iterrows():
        case = condition["case_name"]
        cfd = pd.read_csv(ROOT / condition["cfd_surface_csv"])
        mslf_c = np.loadtxt(ROOT / condition["mslf_file"], delimiter=",")
        tc = tc_all.loc[tc_all["case_name"] == case].copy()
        matched = tc.merge(
            cfd[["global_node_id_1based", "temperature_K"]].rename(
                columns={"temperature_K": "cfd_temperature_K"}
            ),
            left_on="cfd_node_id_1based",
            right_on="global_node_id_1based",
            validate="many_to_one",
        )
        residual = matched["temperature_K"] - matched["cfd_temperature_K"]
        rows.append(
            {
                "case": case,
                "flow_g_s": condition["recorded_coolant_mass_flow_g_s"],
                "cfd_min_C": cfd["temperature_K"].min() - 273.15,
                "cfd_mean_C": cfd["temperature_K"].mean() - 273.15,
                "cfd_max_C": cfd["temperature_K"].max() - 273.15,
                "mslf_min_C": np.nanmin(mslf_c),
                "mslf_mean_C": np.nanmean(mslf_c),
                "mslf_max_C": np.nanmax(mslf_c),
                "tc_min_C": tc["temperature_C"].min(),
                "tc_mean_C": tc["temperature_C"].mean(),
                "tc_max_C": tc["temperature_C"].max(),
                "tc_cfd_bias_K": residual.mean(),
                "tc_cfd_mae_K": residual.abs().mean(),
                "tc_cfd_rmse_K": np.sqrt(np.mean(residual**2)),
                "tc_cfd_max_abs_K": residual.abs().max(),
            }
        )

    summary = pd.DataFrame(rows).sort_values("flow_g_s")
    print("\nCASE SUMMARY SORTED BY RECORDED FLOW")
    print(summary.round(3).to_string(index=False))
    print("\nTC COORDINATE RANGES (mm)")
    print((tc_all[["x_m", "y_m", "z_m"]].agg(["min", "max"]) * 1000).round(3))


if __name__ == "__main__":
    main()
