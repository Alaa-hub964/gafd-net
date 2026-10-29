# GAFD-Net: Graph-Augmented Federated Fraud Detection (revision code)

Code and results for "GAFD-Net: An Empirical Study of Graph-Augmented Federated Fraud Detection with Counterfactual Explainability".

## Data (not included)
- PaySim: https://www.kaggle.com/datasets/ealaxi/paysim1 (200K random sample, seed 42)
- Elliptic: https://www.kaggle.com/datasets/ellipticco/elliptic-data-set (labelled nodes only)
- IEEE-CIS: https://www.kaggle.com/c/ieee-fraud-detection (train transaction + identity merged, 200K random sample, seed 42)

## Environment
Python 3, PyTorch 2.11, PyTorch Geometric 2.8.1, scikit-learn, SciPy, pandas. Run on a Google Colab T4 GPU.

## Files
- `gafd_setup.py`: model, graph builders, partitions, federated training (FedAvg, noisy upload, client-level DP with Renyi accountant), local-shard training.
- `xai10.py`: counterfactual explanations (edge and feature modes), robustness and cross-seed stability.
- `notebooks/run_experiments.ipynb`: all experiments in run order.
- `results/`: result files for every table in the paper.

## Run order
1. Upload `gafd_setup.py` and `xai10.py` to `/content` on Colab.
2. Open `run_experiments.ipynb` and run the cells in order.

## Results files
| File | Content | Seeds |
|---|---|---|
| `results_paysim.json`, `results_ieee.json`, `results_elliptic.json` | central, local shards, FedAvg, noisy upload | 10 |
| `results_noniid.json` | FedAvg vs local under IID and Dirichlet alpha = 1.0, 0.5, 0.1 | 5 |
| `results_ablation10.json` | no message passing, no residual, hidden size 32 | 10 |
| `results_dp10.json` | client-level DP sweep | 10 |
| `results_xai10.json` | explanation quality, robustness, stability | 10 |
| `results_fingraphfl_*.json` | FinGraphFL-style baseline (the IEEE-CIS file holds AUC values only) | 10 |

Older files from earlier runs (`results_ablation.json`, `results_dp.json`, `results_elliptic_test.json`) are superseded and not part of the paper.

## Notes
The FinGraphFL-style baseline is our re-implementation of the main ingredients (GAT on a similarity graph, similarity-weighted aggregation, Laplace noise), not the authors' code.

## Citation
To be added after acceptance.
