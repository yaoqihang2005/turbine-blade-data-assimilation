# Supporting code and results

Run the scripts from the `work` directory after placing the extracted dataset in
`dataset/Blade_temperature_dataset_20260916`.

- `inspect_dataset.py`: validates the six operating conditions and reports source-data statistics.
- `multisource_fusion.py`: maps the multispectral image to CFD coordinates and produces adaptive multisource fields.
- `fuse_temperature.py`: produces the thermocouple-corrected CFD baseline and leave-one-out metrics.
- `make_report_figures.py`: generates the figures used in the report.
- `cross_validation_metrics.csv`: thermocouple-corrected baseline validation results.
- `multisource_cross_validation_metrics.csv`: adaptive multisource validation results.

The six full node-by-node output CSV files remain in the local `work/results` directory because they are large. Each contains CFD node coordinates, source temperatures, and the assimilated temperature estimate.
