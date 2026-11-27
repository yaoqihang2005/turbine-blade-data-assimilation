from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).parent / "dataset" / "Blade_temperature_dataset_20260916"
OUT = Path(__file__).parent / "results"


def kernel(a: np.ndarray, b: np.ndarray, length: float) -> np.ndarray:
    d2 = ((a[:, None, :] - b[None, :, :]) ** 2).sum(axis=2)
    return np.exp(-0.5 * d2 / length**2)


def predict_residual(train_x, train_y, test_x, length, noise=0.08):
    k = kernel(train_x, train_x, length)
    alpha = np.linalg.solve(k + noise * np.eye(len(train_x)), train_y)
    return kernel(test_x, train_x, length) @ alpha


def choose_length_loo(x, y):
    candidates = np.array([0.12, 0.18, 0.25, 0.35, 0.50, 0.70, 1.00])
    scores = []
    for length in candidates:
        errors = []
        for i in range(len(y)):
            keep = np.arange(len(y)) != i
            pred = predict_residual(x[keep], y[keep], x[i:i+1], length)[0]
            errors.append(pred - y[i])
        scores.append(np.sqrt(np.mean(np.square(errors))))
    return float(candidates[int(np.argmin(scores))])


def main():
    OUT.mkdir(exist_ok=True)
    conditions = pd.read_csv(ROOT / "conditions.csv")
    tc_all = pd.read_csv(ROOT / "TC" / "temperatures.csv")
    metrics = []

    for _, condition in conditions.iterrows():
        case = condition["case_name"]
        cfd = pd.read_csv(ROOT / condition["cfd_surface_csv"])
        tc = tc_all[tc_all["case_name"] == case].copy()
        tc = tc.merge(
            cfd[["global_node_id_1based", "temperature_K"]].rename(
                columns={"temperature_K": "cfd_K"}
            ),
            left_on="cfd_node_id_1based",
            right_on="global_node_id_1based",
            validate="one_to_one",
        )

        xyz = cfd[["x_m", "y_m", "z_m"]].to_numpy()
        center = xyz.mean(axis=0)
        scale = xyz.std(axis=0)
        x_all = (xyz - center) / scale
        x_tc = (tc[["x_m", "y_m", "z_m"]].to_numpy() - center) / scale
        residual = (tc["temperature_K"] - tc["cfd_K"]).to_numpy()
        length = choose_length_loo(x_tc, residual)

        loo_pred = []
        for i in range(len(tc)):
            keep = np.arange(len(tc)) != i
            correction = predict_residual(
                x_tc[keep], residual[keep], x_tc[i:i+1], length
            )[0]
            loo_pred.append(tc.iloc[i]["cfd_K"] + correction)
        loo_pred = np.asarray(loo_pred)
        truth = tc["temperature_K"].to_numpy()
        raw = tc["cfd_K"].to_numpy()

        correction_all = predict_residual(x_tc, residual, x_all, length)
        fused = cfd["temperature_K"].to_numpy() + correction_all
        output = cfd[[
            "global_node_id_1based", "zone_id_1based", "surface",
            "zone_node_id_1based", "x_m", "y_m", "z_m", "temperature_K"
        ]].copy()
        output = output.rename(columns={"temperature_K": "cfd_temperature_K"})
        output["tc_residual_correction_K"] = correction_all
        output["fused_temperature_K"] = fused
        output.to_csv(OUT / f"{case}_tc_assimilated.csv", index=False)

        metrics.append({
            "case_name": case,
            "flow_g_s": condition["recorded_coolant_mass_flow_g_s"],
            "selected_length": length,
            "raw_mae_K": np.mean(np.abs(raw - truth)),
            "raw_rmse_K": np.sqrt(np.mean((raw - truth) ** 2)),
            "loo_fused_mae_K": np.mean(np.abs(loo_pred - truth)),
            "loo_fused_rmse_K": np.sqrt(np.mean((loo_pred - truth) ** 2)),
            "fused_min_C": fused.min() - 273.15,
            "fused_mean_C": fused.mean() - 273.15,
            "fused_max_C": fused.max() - 273.15,
        })

    metrics = pd.DataFrame(metrics).sort_values("flow_g_s")
    metrics.to_csv(OUT / "cross_validation_metrics.csv", index=False)
    print(metrics.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
