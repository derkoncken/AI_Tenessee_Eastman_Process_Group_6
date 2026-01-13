import torch
import torch.nn as nn

class LSTMCls(nn.Module):
    def __init__(self, d_in: int, n_cls: int, hidden=128, layers=2, dropout=0.3, bidir=False):
        super().__init__()
        self.lstm = nn.LSTM(d_in, hidden, layers, batch_first=True,
                            dropout=dropout if layers > 1 else 0.0, bidirectional=bidir)
        out = hidden * (2 if bidir else 1)
        self.fc  = nn.Linear(out, n_cls)
        self.bidir = bidir
        self.layers = layers
    def forward(self, x):
        _, (h, _) = self.lstm(x)                    # h: [layers*dirs, B, H]
        h = torch.cat([h[-2], h[-1]], 1) if self.bidir else h[-1]
        return self.fc(h)

class MLPCls(nn.Module):
    def __init__(self,
                 L: int,
                 d_in: int,
                 n_cls: int,
                 widths=(1664, 832, 416, 208, 128),
                 dropout=0.30,
                 use_bn=True,
                 activation="gelu"):

        super().__init__()
        act = nn.GELU() if activation.lower() == "gelu" else nn.ReLU()
        layers = []
        in_dim = L * d_in
        for w in widths:
            layers.append(nn.Linear(in_dim, w))
            if use_bn:
                layers.append(nn.BatchNorm1d(w))
            layers.append(act)
            layers.append(nn.Dropout(dropout))
            in_dim = w
        layers.append(nn.Linear(in_dim, n_cls))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        B, L, D = x.shape
        x = x.reshape(B, L * D)
        return self.net(x)

def build_model(kind: str, L: int, d: int, n_cls: int, device: str):
    factory = {
        "lstm_small": lambda: LSTMCls(
            d_in=d,
            n_cls=n_cls,
            hidden=48,
            layers=1,
            dropout=0.3,
            bidir=False,   # bidirektional, verdoppelt Rechenkosten
        ),
        "lstm_big": lambda: LSTMCls(
            d_in=d,
            n_cls=n_cls,
            hidden=108,
            layers=2,
            dropout=0.3,
            bidir=True,
        ),
        "mlp_small": lambda: MLPCls(
            L=L,
            d_in=d,
            n_cls=n_cls,
            widths=(256, 128, 64),
            dropout=0.30,
            use_bn=True,
            activation="gelu",
        ),
        "mlp_big":  lambda: MLPCls(
            L=L,
            d_in=d,
            n_cls=n_cls,
            widths=(2048, 1024, 512, 256, 128),
            dropout=0.30,
            use_bn=True,
            activation="gelu",
        ),
    }
    if kind.lower() not in factory:
        raise ValueError("MODEL_TYPE muss 'lstm' oder 'mlp' sein.")
    return factory[kind.lower()]().to(device)