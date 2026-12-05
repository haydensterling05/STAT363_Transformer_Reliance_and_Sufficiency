# Statistics 363: Reliance and Sufficiency of the Transformer’s Sublayers on Synthetic Language Tasks
#### Author: Hayden Sterling

This is a final project for Statistics 363: Deep Learning at Northwestern University. It explores the Transformer architecture's reliance on both its sublayers (attention and the MLP) and the sufficiency of each individual sublayer to solve tasks in isolation. This README explains the respository's structure and how to reproduce the analysis in full.

A full description of the project's objective, data, methodology, experiments, results, and conclusions can be found in the report PDF under `/report`. 

**Repository Structure:** 
- `\notebooks` contains the following three notebooks in .ipynb and .html form:
     - `data_generation.ipynb`: this contains the code used to generate the SV and QA task datasets. 
     - `model_and_depth_tuning.ipynb`: this contains the initial model runs and the depth hyperparameter tuning runs, showing why 2 transformer layers were selected for the final model. 
     - `experiments.ipynb`: this is the main notebook used to run the experiments, drawing on the functions from `model.py` to run both experiments and produce the evaluation plots.
- `\report` contains the final report PDF and the presentation PDF.
- `\scripts` includes the `model.py` script the functions used to build and evaluate the model.
- `README.md` is the file containing this repository description.
- `requirements.txt` contains the exact packages and their versions used while building this project.

Each of the three notebooks contains short explanations of each code cell. 

The output files created by `experiments.ipynb` are `exp_full_models.csv`, `exp1_predictions.npz`, `exp2_models.csv` and `exp2_mlp_mean.csv`. 

**To reproduce the full analysis from this project: **

1. Clone the repo and place the `model.py` file in the same directory as the three notebooks.
2. Ensure that the following packages are installed to your environment: `pandas`, `numpy`, `torch`, and `matplotlib`. Exact package versions are in `requirements.txt`. 
3. Tun each of the three notebooks in this order: (1) `data_generation.ipynb`, (2) `model_and_depth_tuning.ipynb`, and (3) `experiments.ipynb`. This will reproduce every single plot and table in the report and presentation.

A fixed seed is used for all code, although exact numerical results may vary across machines. This project was built using an Apple M3 CPU, and the total runtime was ~2.5 hours. This could be greatly accelerated using a GPU, and the code opts to use a GPU if available. 
