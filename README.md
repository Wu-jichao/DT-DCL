# DT-DCL

DT-DCL is a PyTorch implementation for unsupervised domain adaptation in fault diagnosis. This release includes code only; the source and target datasets are not distributed.

## Installation

Use Python 3.9. For example, install PyTorch 2.0.0 for CUDA 11.8 and the remaining dependencies:

```bash
python -m pip install torch==2.0.0 --index-url https://download.pytorch.org/whl/cu118
python -m pip install -r requirements.txt
```

For CPU execution, install the PyTorch CPU build instead and pass `--device cpu`.

## Run an example

From this directory, replace the example paths with your own MAT files:

```bash
python run_experiment.py --source /path/to/source.mat --target /path/to/target.mat --config configs/example.json --output runs/example
```

Edit [`configs/example.json`](configs/example.json) to set the run label, seed list, epoch count, and batch size. The example uses a batch size of **128**. Other training options are defined in [`dtdcl/config.py`](dtdcl/config.py) and can be overridden in the JSON file. Use a new `--output` directory for each run.

## Module call flow

```text
run_experiment.py
  -> config.py + data/matlab.py
  -> engine/training.py
       -> models/network.py
       -> losses/contrastive.py + losses/entropy.py
       -> engine/evaluation.py after each epoch
       -> reporting/csv_logs.py via the epoch callback
  -> reporting/csv_logs.py + reporting/plots.py for final outputs
```

Modules below the entry point are in `dtdcl/`. Training calls the shared model and the loss functions for each batch. After each epoch, evaluation measures accuracy on the separate target test split, and reporting records the results.

## Data and outputs

Use MAT files readable by SciPy, with one 1,024-value sample per row. The source file needs `train` and `label_train`. The target file needs `train`, `test`, and `label_test`; target training labels are not used. Use labels 0 through 4 with the same class mapping in both domains. Each training split must contain at least one full batch.

`loss_runs.csv` contains per-epoch training losses and target-test accuracy (%). All target test samples are evaluated, including an incomplete last batch. `task_summary.csv` reports final-epoch accuracy. Figures are saved as PNG and SVG.

Run `python -m unittest discover -s tests` to check the loader, losses, and evaluation without the experimental datasets.
