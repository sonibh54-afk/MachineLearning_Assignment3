# Machine Learning Assignment 3 — CIFAR-10

The notebook `ML_Assignment3_Simplified.ipynb` covers Q1, Q2, Q3 and the Q4 bonus.
It follows the assignment's 45,000 / 5,000 stratified split and does not use the
10,000-image official test set for model selection.

## Running the notebook

Open a terminal in this folder:

```bash
python -m venv .venv
source .venv/bin/activate          # Linux / macOS
# .venv\Scripts\activate         # Windows, instead of the line above
python -m pip install -r requirements.txt
```

Open the notebook in Jupyter or VS Code and select the `.venv` kernel.
Run the cells in their existing order.

- First set `MODE = "quick"` in the setup cell and run all cells. This is a small
  code check, **not a valid assignment result**.
- Next set `MODE = "full"`, restart the notebook kernel, and run all cells.
  Full mode trains on the 45k training images, selects using the 5k validation
  images, and evaluates on all 10k official test images at the end.
- Save the executed notebook and use the tables and figures in `results/full/`
  when writing the CVPR-format report.

CIFAR-10 is downloaded automatically on the first run. Full mode will take
substantially longer than quick mode, especially on a CPU laptop. The notebook
uses CPU automatically when CUDA is unavailable. Do not change the experimental
choices after seeing official test results.

## What the notebook saves

- `split.npz`: exact training/validation split indices
- `permutations.npz`: fixed pixel and tile permutations
- `*_history.csv`, model `.pt` files, and `.png` plots
- Q1/Q2 test results; Q3 reconstruction, denoising and probe results
- Q4 full SVM sweep, support-vector examples and clustering results

For reproducibility, after your final run save the installed package versions:

```bash
python -m pip freeze > environment.txt
```

The submission also needs a CVPR-style two-column PDF report of at most 10 pages
(excluding references) and a GitHub repository. Put your name, roll number,
repository link and final commit hash on the first page, and record the commands,
split seed and experiment settings in the report or repository.

## Validation performed before delivery

- Notebook JSON and Python code were checked for syntax and structure.
- All code cells were executed in order in the quick configuration using a small,
  **synthetic CIFAR-shaped data source** to exercise training, evaluation, plots,
  SVMs and clustering. This is a code-path test; it is not CIFAR-10 training.
- **Full CIFAR-10 experiments have not been run here.** No accuracy or loss values
  were fabricated or saved in the delivered notebook.
