# Haptilisten model report

Model: **mlp 256**, trained 2026-12-18 01:48

Test clips: accuracy **88.7%**, macro precision **0.821**, macro recall **0.917**, macro F1 **0.860**

## All models

Chosen by validation macro F1; test numbers are shown for reference.

| Model | Val F1 | Test accuracy | Test precision | Test recall | Test F1 | Head parameters | Total with YAMNet | Size | Train time |
|---|---|---|---|---|---|---|---|---|---|
| logistic C=0.1 | 0.792 | 83.8% | 0.721 | 0.911 | 0.776 | 4,100 | n/a | 41.5 KB | 3.5 s |
| logistic C=1 | 0.785 | 84.7% | 0.725 | 0.914 | 0.783 | 4,100 | n/a | 41.5 KB | 5.9 s |
| mlp 256 (chosen) | 0.822 | 88.7% | 0.821 | 0.917 | 0.860 | 263,428 | n/a | 3120.1 KB | 10.8 s |

## Per class (test clips)

| Class | Precision | Recall | F1 | Avg precision | Clips |
|---|---|---|---|---|---|
| horn | 0.63 | 0.87 | 0.73 | 0.80 | 116 |
| siren | 0.95 | 0.99 | 0.97 | 0.99 | 73 |
| alarm | 0.74 | 0.93 | 0.82 | 0.93 | 15 |
| background | 0.97 | 0.88 | 0.92 | 0.98 | 532 |

## Confusion matrix (rows = true, columns = predicted)

| | horn | siren | alarm | background |
|---|---|---|---|---|
| **horn** | 101 | 1 | 1 | 13 |
| **siren** | 0 | 72 | 0 | 1 |
| **alarm** | 1 | 0 | 14 | 0 |
| **background** | 59 | 3 | 4 | 466 |

## False alerts on background clips

- horn: 8.1% (threshold 0.6)
- siren: 0.4% (threshold 0.55)
- alarm: 0.0% (threshold 0.7)

## Data

- Embedding frames: 28,942 train, 5,179 val, 5,299 test
- Clips: 2,520 train, 638 val, 736 test
- Embedding size: 1024

## Charts

![confusion_matrix.png](confusion_matrix.png)
![confusion_matrix_normalized.png](confusion_matrix_normalized.png)
![threshold_curves.png](threshold_curves.png)
![precision_recall_curves.png](precision_recall_curves.png)
![learning_curves.png](learning_curves.png)
![training_curve.png](training_curve.png)
