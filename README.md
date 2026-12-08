# PN/A numerical analyses

Selected numerical workflows associated with manuscript WR117092. This deposit covers the supplied model and analysis routines, not every supplementary analysis. Each command requires an explicit selection; there is no batch reproduction command.

Use Python 3.13 and run from this directory:

```sh
python -m pip install -r requirements.txt
python train_models.py --model RF
python shap_analysis.py --scope training --component 1
python causal_analysis.py --analysis ate --treatment HRT
```

Training accepts `KNN`, `RF`, `XGBoost`, `LSTM`, `GRU` or `Transformer` and reports NRE metrics only. Neural models retain their original joint training. SHAP requires the saved RF model and prints the five leading contributions. Causal analysis accepts `ate`, `scenario`, `network` or `bootstrap` and prints the selected treatment. Bootstrap can be slow. Fitted models can be saved; separate result tables and figures are not exported.

Inputs are `data/DATA.csv` and `data/DATA_doi.xlsx`; preserve row order. Time windows are constructed in memory. Optional literature processing expects a separately supplied `raw_reference.csv`, which is not distributed, so the original literature-screening stage is not independently reproducible from this deposit.

Model settings affecting numerical results are retained. Floating-point neural results can vary with hardware and library versions. Copyright remains with the manuscript authors; no general reuse license is granted by this deposit.