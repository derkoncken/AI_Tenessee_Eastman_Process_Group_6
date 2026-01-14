import os
import time
from pathlib import Path
import io
import sys
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator

import numpy as np
import torch
from torch.utils.data import DataLoader

from functions.load_data import load_dir
from functions.standardize import Standardizer
from functions.sequence import SequenceDataset
from functions.models import build_model
from functions.training import train
from functions.evaluation import evaluate, benchmark, plot_cm

# python 3.12.4


TRAIN_DIR = Path("./datasets_training")
TEST_DIR  = Path("./datasets_testing")

SEQ_LEN    = 50
BATCH_SIZE = 128
LR         = 1e-3
EPOCHS     = 20
VAL_SPLIT  = 0.2
DEVICE     = "cuda" if torch.cuda.is_available() else "cpu"
AVAIABLE_MODEL_TYPES = ["lstm_small", "mlp_small", "lstm_big", "mlp_big"]

def main():
    os.system("clear")
    print("Choose from the following model types:")
    
    for model_type in AVAIABLE_MODEL_TYPES:
        print(f" - {model_type}")
    choosen_model_types = input("Enter model types separated by commas: ").split(",")

    seq_len = int(input(f"Sequence-Length (default: {SEQ_LEN}): ") or SEQ_LEN)
    batch_size = int(input(f"Batch Size (default: {BATCH_SIZE}): ") or BATCH_SIZE)
    epochs = int(input(f"Number of Epochs (default: {EPOCHS}): ") or EPOCHS)

    class Tee:  # Aufzeichnen der Konsolenausgabe
        def __init__(self, *streams):
            self.streams = streams

        def write(self, data):
            for s in self.streams:
                s.write(data)

        def flush(self):
            for s in self.streams:
                s.flush()

    buffer = io.StringIO()
    original_stdout = sys.stdout
    sys.stdout = Tee(original_stdout, buffer)

    print("\n=== Meta-Parameters ===")
    print(f"Sequence-Length: {seq_len}")
    print(f"Batch Size:      {batch_size}")
    print(f"Epochs:          {epochs}")

    # 1) Laden
    X_tr, y_tr = load_dir(TRAIN_DIR, "d*.dat",    seq_len)
    X_te, y_te = load_dir(TEST_DIR,  "d*_te.dat", seq_len)

    # 2) Standardisieren (fit nur auf Train)
    std = Standardizer().fit(X_tr)
    X_tr, X_te = std.transform(X_tr), std.transform(X_te)

    # 3) Datasets
    train_ds = SequenceDataset(X_tr, y_tr)
    test_ds  = SequenceDataset(X_te, y_te)

    # 4) Loader
    tr_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    te_loader = DataLoader(test_ds,  batch_size=batch_size, shuffle=False)

    confusion_matrixs = []
    train_histories = []  # Liste von (model_type, [loss_per_epoch])

    for model_type in choosen_model_types:
        report = []
        print("\n")
        print("==================== MODEL TYPE: " + str(model_type) + " ====================")
        d = X_tr.shape[2]; n_cls = len(np.unique(y_tr))
        model = build_model(model_type, seq_len, d, n_cls, DEVICE)

        # 5) Benchmark
        bench_sample = X_te[0]
        med_ms, p95_ms = benchmark(model, bench_sample, DEVICE, warmup=50, iters=500)
        print("BENCHMARK (1 Batch):")
        print(f"Median: {med_ms:.3f} ms  |  p95: {p95_ms:.3f} ms  |  ~{1000.0/med_ms:.1f} inferences/s (median)\n")

        # 6) Train (nur auf allen Trainingsdaten)
        model, train_losses = train(model, tr_loader, epochs, LR, DEVICE)
        train_histories.append((model_type.strip(), train_losses))

        # 7) Test
        cm = evaluate(model, te_loader, DEVICE, model_type=model_type)
        confusion_matrixs.append((model_type.strip(), cm))

    # 8) Save Report
    sys.stdout = original_stdout
    report = input("Save Report / Confusion-Matrix? (y/n): ").strip().lower()
    if report == "y":
        with open("log.txt", "w", encoding="utf-8") as f:
            f.write(buffer.getvalue())

        for mt, cm in confusion_matrixs:
            plot_cm(cm, [str(i) for i in range(cm.shape[0])], save_path=f"confusion_matrix_{mt}.png")

        # Plot train-loss curves
        if train_histories:
            plt.figure(figsize=(8, 5))
            for mt, losses in train_histories:
                epochs_range = list(range(1, len(losses) + 1))
                plt.plot(epochs_range, losses, marker='o', label=mt)
            plt.xlabel("Epoch")
            plt.ylabel("Train Loss")
            plt.title("Train Loss per Epoch")
            plt.grid(True)
            plt.legend()
            ax = plt.gca()
            ax.xaxis.set_major_locator(MaxNLocator(integer=True))
            plt.xticks(epochs_range)
            plt.savefig("train_loss_plot.png")
            plt.close()
            print(" Confusion-Matrix / Train-loss plot saved ")
                    
if __name__ == "__main__":
    main()
