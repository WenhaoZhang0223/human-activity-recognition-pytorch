# Human Activity Recognition with PyTorch

This project builds a PyTorch deep neural network pipeline for human activity recognition from multivariate wearable sensor time-series data. It classifies 19 daily and sports activities using the raw `125 x 45` sensor signals from the Daily and Sports Activities dataset.

The project was converted from an earlier R/Keras coursework workflow into a cleaner PyTorch implementation with reusable data loading, model training, hyperparameter search, validation tracking, early stopping, and final test evaluation.

## Results

The best model was a regularized fully connected DNN / MLP using dropout, weight decay, and early stopping. It was selected based on validation macro F1.

### Final Test Performance

| Model | Accuracy | Macro Precision | Macro Recall | Macro F1 |
|---|---:|---:|---:|---:|
| Regularized DNN | 0.9853 | 0.9858 | 0.9853 | 0.9852 |

### Validation Performance

| Model | Accuracy | Macro Precision | Macro Recall | Macro F1 |
|---|---:|---:|---:|---:|
| Regularized DNN | 0.9859 | 0.9864 | 0.9859 | 0.9858 |
| Baseline DNN | 0.9786 | 0.9789 | 0.9786 | 0.9783 |

The regularized model outperformed the baseline model on all validation metrics. The close agreement between accuracy, macro precision, macro recall, and macro F1 also suggests balanced performance across the 19 activity classes rather than strong performance on only a few categories.

### Best Hyperparameters

Grid search was performed over learning rate, batch size, and weight decay. The best configuration was:

| Learning Rate | Batch Size | Weight Decay | Best Val Accuracy | Best Val Macro F1 | Epochs |
|---:|---:|---:|---:|---:|---:|
| 0.001 | 128 | 0.0001 | 0.9865 | 0.9864 | 31 |

Stronger regularization with `weight_decay=0.001` generally reduced validation performance, suggesting that excessive regularization limited the model's ability to learn useful patterns from the sensor data.

## Dataset
The dataset is from: https://archive.ics.uci.edu/ml/datasets/Daily+and+Sports+Activities
The dataset is expected in this local structure:

```text
daily+and+sports+activities/data/aXX/pY/sZZ.txt
```

Each text file is parsed as one multivariate time-series sample with shape:

```text
125 timesteps x 45 sensor features
```

The activity label is derived from the folder name `a01` to `a19`. The raw dataset is not included in this repository because of its size.

## Method

The raw sensor matrix is flattened from `125 x 45` into `5625` input features. The data is split into training, validation, and test sets using stratified sampling. Standardization is fitted only on the training data and then applied to validation and test data to avoid data leakage.

Two PyTorch MLP models are implemented:

| Model | Architecture |
|---|---|
| Baseline DNN | `5625 -> 256 -> 128 -> 19` |
| Regularized DNN | `5625 -> 256 -> dropout -> 128 -> dropout -> 64 -> 19` |

The regularized model uses:

- Dropout to reduce reliance on individual hidden units
- Weight decay as L2 regularization
- Early stopping based on validation macro F1
- Grid search for hyperparameter selection

## Project Structure

```text
src/data.py       Data parsing, splitting, standardization, Dataset/DataLoader helpers
src/models.py     Baseline and regularized PyTorch MLP models
src/train.py      Training loop, grid search, early stopping, final evaluation
src/evaluate.py   Accuracy, macro precision, macro recall, and macro F1 evaluation
requirements.txt  Python dependencies
```

## How to Run

Create or activate a Python environment with PyTorch installed. For example:

```powershell
conda activate pytorch3.11
python -m pip install -r requirements.txt
```

Run a quick smoke test:

```powershell
python -m src.train --smoke
```

Run the full experiment:

```powershell
python -m src.train
```

The training script writes metrics and checkpoints under `outputs/`. These generated files are ignored by Git.

## Key Takeaways

- Achieved `98.53%` final test accuracy on 19-class human activity recognition.
- Achieved `0.9852` final test macro F1, indicating balanced multiclass performance.
- Regularization improved validation performance compared with the baseline DNN.
- Moderate weight decay (`0.0001`) worked better than stronger weight decay (`0.001`).
- The PyTorch pipeline keeps preprocessing, training, model selection, and evaluation reproducible.
