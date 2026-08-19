# Ringkasan Hasil Benchmark

| Model | Precision | Recall | F1-Score | Accuracy | FPR | FNR | PR-AUC | Inference Time per Sample (ms) |
|---|---|---|---|---|---|---|---|---|
| Isolation Forest | 0.5111 | 0.6928 | 0.5882 | 0.8124 | 0.1589 | 0.3072 | 0.7198 | 0.0036 |
| Local Outlier Factor | 0.2361 | 0.943 | 0.3776 | 0.3987 | 0.7318 | 0.057 | 0.8231 | 0.0056 |
| One-Class SVM | 0.2531 | 0.9838 | 0.4026 | 0.4354 | 0.6961 | 0.0162 | 0.9127 | 0.0284 |
| Elliptic Envelope | 0.759 | 0.776 | 0.7674 | 0.909 | 0.0591 | 0.224 | 0.8684 | 0.0001 |