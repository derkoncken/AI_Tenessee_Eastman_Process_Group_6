import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, classification_report
from typing import List
import torch
from sklearn.metrics import accuracy_score, f1_score
import time
import seaborn as sns
from typing import Tuple


@torch.no_grad()
def _predict(model, loader, device) -> Tuple[np.ndarray, np.ndarray]:
    model.eval()
    y_true, y_pred = [], []
    for xb, yb in loader:
        preds = model(xb.to(device)).argmax(1).cpu().numpy()
        y_true.append(yb.numpy()); y_pred.append(preds)
    return np.concatenate(y_true), np.concatenate(y_pred)

def compute_fault_detection_metrics(y_true: np.ndarray, y_pred: np.ndarray, normal_class: int = 0):
    """
    Binäre Fehlererkennung aus Mehrklassen-Labels ableiten:
    - Positiv = Fehler (alle Klassen != normal_class)
    - Negativ = Normal (Klasse == normal_class)

    Returns dict mit TP, FN, FP, TN, FAR, TPR, MDR, TNR.
    """
    y_true_bin = (y_true != normal_class).astype(np.int32)  # 1 = Fehler, 0 = Normal
    y_pred_bin = (y_pred != normal_class).astype(np.int32)

    TP = int(((y_true_bin == 1) & (y_pred_bin == 1)).sum())
    FN = int(((y_true_bin == 1) & (y_pred_bin == 0)).sum())
    FP = int(((y_true_bin == 0) & (y_pred_bin == 1)).sum())
    TN = int(((y_true_bin == 0) & (y_pred_bin == 0)).sum())

    FAR = FP / (FP + TN + 1e-12)  # False Alarm Rate
    TPR = TP / (TP + FN + 1e-12)  # Trefferquote für Fehler
    MDR = 1.0 - TPR               # Missed Detection Rate
    TNR = 1.0 - FAR               # Spezifität

    return {"TP": TP, "FN": FN, "FP": FP, "TN": TN,
            "FAR": FAR, "TPR": TPR, "MDR": MDR, "TNR": TNR}

def evaluate(model, loader, device, model_type: str = "model"):
    yt, yp = _predict(model, loader, device)
    acc = accuracy_score(yt, yp)
    f1m = f1_score(yt, yp, average="macro")
    f1w = f1_score(yt, yp, average="weighted")
    cm  = confusion_matrix(yt, yp)
    print("TEST RESULTS (FAULT CLASSIFICATION):")
    print(f"Accuracy:      {acc:.4f}")
    print(f"F1 (macro):    {f1m:.4f}")
    print("Classification report:\n", classification_report(yt, yp, digits=3))
    det = compute_fault_detection_metrics(yt, yp, normal_class=0)
    print("TEST RESULTS (FAULT DETECTION)")
    print(f"TP={det['TP']}  FN={det['FN']}  FP={det['FP']}  TN={det['TN']}")
    print(f"FAR (False Alarm Rate): {det['FAR']:.4f}")
    print(f"TPR (Recall for faults): {det['TPR']:.4f}")

    print("\n")
    
    return cm

@torch.inference_mode()
def benchmark(model, sample: np.ndarray, device: str, warmup: int = 50, iters: int = 500, inner_loops: int = 10):
    model.eval().to(device)
    x = torch.from_numpy(sample.astype(np.float32)).unsqueeze(0).to(device)

    # Warm-up
    for _ in range(warmup):
        _ = model(x)
    if device == "cuda":
        torch.cuda.synchronize()

    times_ms = []
    for _ in range(iters):
        t0 = time.perf_counter()
        for _ in range(inner_loops):
            _ = model(x)
        if device == "cuda":
            torch.cuda.synchronize()
        dt_ms = (time.perf_counter() - t0) * 1000.0 / inner_loops
        times_ms.append(dt_ms)

    times = np.array(times_ms, dtype=np.float64)
    median_ms = float(np.median(times))
    p95_ms    = float(np.percentile(times, 95))
    return median_ms, p95_ms

def plot_cm(cm: np.ndarray, labels, save_path="confusion_matrix.png"):
    plt.figure(figsize=(10, 8))
    ax = sns.heatmap(
        cm, annot=False, fmt="d",
        xticklabels=labels, yticklabels=labels, cbar=True
    )
    ax.set_xlabel("Vorhergesagt")
    ax.set_ylabel("Wahr")
    ax.set_title("Confusion Matrix (Test)")
    plt.tight_layout()

    # PNG speichern
    plt.savefig(save_path, dpi=300)