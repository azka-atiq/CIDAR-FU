# CIDER-FU: Federated Unlearning for NIH Chest X-rays

This repository contains a complete notebook implementation of CIDER-FU (Client-Independent, Sequential, Verifiable Federated Unlearning) for cross-silo medical image classification on the NIH Chest X-ray dataset.

The implementation uses six synthetic hospitals derived from a deterministic, patient-ID-based partition of the NIH records. It includes federated training, privacy-preserving client fingerprints, CIDER-FU unlearning, sequential deletion, verification, baseline comparisons, ablations, and statistical analysis.

## Notebook

- [CIDER_FU_NIH_ChestXray.ipynb](CIDER_FU_NIH_ChestXray.ipynb)

The notebook implements the following workflow:

1. Load and validate NIH Chest X-ray metadata and images.
2. Create six patient-independent hospital partitions and train/validation/test splits.
3. Train a ResNet-18 multi-label classifier with federated averaging.
4. Build compact, privacy-preserving client fingerprints.
5. Apply CIDER-FU to forget selected clients without using forgotten-client data at deletion time.
6. Support recursive/sequential client deletion.
7. Compare CIDER-FU with retraining and multiple empirical unlearning baselines.
8. Evaluate utility, forgetting, fairness, calibration, membership inference, runtime, and efficiency.
9. Generate result tables, figures, statistical tests, and component ablations.

## Dataset

The notebook expects the NIH Chest X-ray dataset (`nih-chest-xrays/data`) containing `Data_Entry_2017.csv` and the chest X-ray image folders.

### Kaggle

Kaggle is the recommended environment:

1. Create or open a Kaggle notebook.
2. Enable internet access.
3. Add the `nih-chest-xrays/data` dataset.
4. Upload or open `CIDER_FU_NIH_ChestXray.ipynb`.
5. Run all cells.

The notebook automatically checks common Kaggle locations and the KaggleHub cache. It can attempt a KaggleHub download as a fallback.

### Local or other environments

Set `NIH_DATA_DIR` to the directory containing `Data_Entry_2017.csv`:

```bash
export NIH_DATA_DIR=/path/to/nih-chest-xrays
jupyter notebook CIDER_FU_NIH_ChestXray.ipynb
```

The directory must include the NIH metadata CSV and preserve the dataset's image-directory structure.

## Requirements

The notebook is designed for a Kaggle/Python environment with:

- Python 3
- PyTorch and torchvision
- NumPy
- pandas
- scikit-learn
- SciPy
- matplotlib
- KaggleHub (only for dataset download fallback)

The notebook attempts to install KaggleHub when it is unavailable. A CUDA-capable GPU is recommended; CPU execution is supported but substantially slower.

## Running

Run the notebook cells in order. The final workflow cell executes the complete study and writes outputs to `cider_fu_outputs/` in the notebook working directory.

The default configuration:

- Uses 6 hospitals.
- Uses a 128 x 128 image size.
- Uses a pretrained ResNet-18 backbone.
- Trains for 8 federated rounds.
- Runs 5 random seeds.
- Forgets hospital 4 (`forget_client = 3`, 0-indexed) by default.
- Uses sequential deletion order `[3, 1, 5]`.

These settings can be changed in the `CFG` dictionary in the notebook. A complete NIH run and the configured multi-seed study can be computationally expensive.

## Outputs

The notebook creates `cider_fu_outputs/` with tables and figures for experiments and analyses, including:

- Utility and forgetting metrics.
- Fairness and calibration results.
- Membership-inference diagnostics.
- Runtime and efficiency measurements.
- Baseline comparisons.
- CIDER-FU component ablations.
- Statistical summaries and figures.
- Sequential-deletion outputs.

Exact filenames depend on the notebook configuration and completed experiment stages.

## License

MIT License. See [LICENSE](LICENSE).
