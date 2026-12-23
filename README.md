# PyTorch ML Experiment (`model`)

PyTorch (`torch`, `torchvision`) and `scikit-learn` training script (`Model.py`) with a Roboflow-formatted dataset under `DATASET/` (`train/`, `valid/`, `test/`, `classData.csv`, `detect_dataset.csv`).

## Files

- `Model.py` — Data preprocessing, PyTorch model definition, training & evaluation loop
- `DATASET/` — Dataset splits and CSV annotations (`README.dataset.txt`, `README.roboflow.txt`)

## Setup

```bash
pip install torch torchvision scikit-learn numpy pandas
python Model.py
```

## License

Released under the [MIT License](LICENSE).
