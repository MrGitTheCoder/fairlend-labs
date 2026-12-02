# Chapter 8 lab (as printed in the book; epochs reduced for a quick test run)
from common import X_tr, X_te, y_tr, y_te, s_te

import torch, torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from sklearn.preprocessing import StandardScaler

scaler = StandardScaler().fit(X_tr)
Xtr = torch.tensor(scaler.transform(X_tr), dtype=torch.float32)
Xte = torch.tensor(scaler.transform(X_te), dtype=torch.float32)
ytr = torch.tensor(y_tr.values, dtype=torch.float32)

def make_model(d):
    return nn.Sequential(nn.Linear(d, 64), nn.ReLU(), nn.Linear(64, 1))

train_loader = DataLoader(TensorDataset(Xtr, ytr), batch_size=256, shuffle=True)

from opacus import PrivacyEngine

def train(epsilon=None, epochs=10, delta=1e-5):
    model = make_model(Xtr.shape[1])
    opt = torch.optim.SGD(model.parameters(), lr=0.1)
    loader = train_loader
    engine = None
    if epsilon is not None:
        engine = PrivacyEngine()
        model, opt, loader = engine.make_private_with_epsilon(
            module=model, optimizer=opt, data_loader=train_loader,
            target_epsilon=epsilon, target_delta=delta,
            epochs=epochs, max_grad_norm=1.0)
    loss_fn = nn.BCEWithLogitsLoss()
    for _ in range(epochs):
        for xb, yb in loader:
            opt.zero_grad()
            loss_fn(model(xb).squeeze(1), yb).backward()
            opt.step()
    spent = engine.get_epsilon(delta) if engine else float("inf")
    return model, spent

from fairlearn.metrics import MetricFrame, true_positive_rate
from sklearn.metrics import accuracy_score

for eps in [None, 8, 1]:
    model, spent = train(eps, epochs=3)
    with torch.no_grad():
        pred = (torch.sigmoid(model(Xte)).squeeze(1) > 0.5).int().numpy()
    mf = MetricFrame(metrics=true_positive_rate, y_true=y_te, y_pred=pred,
                     sensitive_features=s_te["location"])
    print(f"eps={spent:.2f}  acc={accuracy_score(y_te, pred):.3f}  "
          f"TPR gap={mf.difference():.3f}")

from sklearn.metrics import roc_auc_score

def mia_auc(model, n=2000):
    loss = nn.BCEWithLogitsLoss(reduction="none")
    with torch.no_grad():
        l_in = loss(model(Xtr[:n]).squeeze(1), ytr[:n])
        l_out = loss(model(Xte[:n]).squeeze(1),
                     torch.tensor(y_te.values[:n], dtype=torch.float32))
    scores = torch.cat([-l_in, -l_out]).numpy()
    labels = [1] * len(l_in) + [0] * len(l_out)
    return roc_auc_score(labels, scores)

for eps in [None, 1]:
    model, _ = train(eps, epochs=3)
    print(eps, "attack AUC:", round(mia_auc(model), 3))
