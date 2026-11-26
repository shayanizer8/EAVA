Authored scenario CSV batches, one file per domain and risk tier.

New batches go in a new file whose name sorts after all existing ones (e.g.
`x_batch2_calm_risk.csv`), in new scenario families. Two things keep earlier results
comparable: `frozen_splits.json` fixes the split of every earlier family (only new families
are assigned), and appending rows at the end of the file order leaves the simulated emotion
readings of earlier rows unchanged. `scripts/build_dataset.py` uses the frozen map
automatically.
