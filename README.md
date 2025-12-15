## Synthetic Data Generation with Diffusion Models

This repository contains a project for **generating synthetic tabular/time-series data using diffusion models**.
The original implementation was written entirely in the notebook `Diff.ipynb`; it has now been split into
reusable Python modules so the project is clean and GitHub-ready.

---

## Project structure

- `src/diffusion_project/`
  - `__init__.py` – package init
  - `models.py` – `DiffusionModel`, `EnhancedDiffusionModel`, attention and embedding blocks
  - `pipeline.py` – `FinDiffusionPlus` end-to-end pipeline (preprocessing, diffusion, training, generation, evaluation)
  - `visualization.py` – numeric and categorical comparison plots between real and synthetic data
- `Diff.ipynb`
  - Main interactive notebook; now imports everything from `diffusion_project` instead of redefining classes.
- `main.py`
  - Script entry point mirroring the notebook flow: load data, train, generate, evaluate, and save `res.csv`.
- `requirements.txt`
  - Python dependencies for the project.

---

## Usage

1. **Install dependencies**:

```bash
pip install -r requirements.txt
```

2. **Run the full pipeline as a script**:

```bash
python main.py
```

This will:

- load the CSV at `/notebooks/data.csv`,
- preprocess and sequence the data,
- train the diffusion model,
- generate synthetic samples,
- evaluate them against the real data,
- save the synthetic data to `res.csv` and export plots.

3. **Use the notebook for experiments**:

Open `Diff.ipynb` and run the cells. The heavy code now comes from:

```python
from diffusion_project.models import DiffusionModel, EnhancedDiffusionModel
from diffusion_project.pipeline import FinDiffusionPlus
from diffusion_project.visualization import plot_numeric_comparisons, plot_categorical_comparisons
```

You can tweak hyperparameters, add analysis cells, or change plotting logic directly in the notebook while
reusing the same underlying Python modules.
