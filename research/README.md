Scenario generation, annotation tools, training, evaluation, metrics, and reports.

- `scenarios_sample.csv`: example authored pairs in the scenario CSV format.
- `scenarios/`: authored scenario batches used to build the dataset.
- `dataset.py`: expands scenario pairs into `PolicyExample` training rows.
- `policy/`: prompt format, LoRA training, prediction, and evaluation metrics.
