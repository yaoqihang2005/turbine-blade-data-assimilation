# Turbine Blade Measurement and Data Assimilation

Course project for **Measurement Principles and Technologies**.

The project contains two connected parts:

1. Design of a turbine-blade cooling test measurement system, including flow,
   pressure and temperature sensors, remote data acquisition, wiring and safety.
2. Reconstruction of complete blade-surface temperature fields by combining a
   CFD prior with thermocouple and multispectral light-field measurements.

## Main results

Six coolant-flow conditions were processed. At the fourteen available
thermocouple locations, leave-one-sensor-out validation gave:

- Raw CFD mean MAE: **26.48 K**
- CFD plus thermocouple residual assimilation mean MAE: **9.87 K**
- Mean MAE reduction: **62.7%**

The multispectral contribution is adaptively down-weighted when registration or
radiometric inconsistency does not improve held-out thermocouple prediction.

## Repository layout

- `output/`: final editable report, submission PDF and compact support package.
- `work/*.py`: dataset inspection, assimilation, plotting and report generation.
- `work/results/*.csv`: compact cross-validation summaries.
- `work/report_figures/`: figures used in the report.
- `Project Design Description (2).pdf`: assignment description.
- `Project Design Report (2).docx`: supplied report template.

## Data

The original dataset archive is about 161 MB and exceeds GitHub's normal
100 MB per-file limit, so it is intentionally excluded from Git. Extract it as:

```text
work/dataset/Blade_temperature_dataset_20260916/
```

The full node-level assimilated CSV files are also excluded because they are
generated artifacts. Run `work/fuse_temperature.py` and
`work/multisource_fusion.py` to reproduce them.

## Final deliverables

- `output/Turbine_Blade_Measurement_and_Data_Assimilation_Report.docx`
- `output/Turbine_Blade_Measurement_and_Data_Assimilation_Report.pdf`
- `output/Supporting_Code_and_Results.zip`
