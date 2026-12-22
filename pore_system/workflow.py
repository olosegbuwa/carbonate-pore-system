import numpy as np
import torch
from torch import nn
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import accuracy_score, f1_score
from .model import BottleneckPoreViT

DIMS = dict(vis=704, ctx=1408, geo=10, spa=13)


def synthetic_data(n_sections=80, seed=42):
    """Generate artificial feature vectors and grouped labels for demonstration."""
    rng = np.random.default_rng(seed)
    labels = np.arange(n_sections) % 5
    groups = np.repeat(np.arange(n_sections), 3)
    y = labels[groups]
    x = {}
    for key, dim in DIMS.items():
        centres = rng.normal(0, 0.6, (5, dim))
        section_noise = rng.normal(0, 0.6, (n_sections, dim))
        x[key] = (centres[y] + section_noise[groups] +
                  rng.normal(0, 1, (len(y), dim))).astype("float32")
    return x, y, groups


def fit_preprocessing(x, indices):
    fitted = {}
    for key, values in x.items():
        scaler = StandardScaler().fit(values[indices])
        pca = None
        if key in ("vis", "ctx"):
            pca = PCA(n_components=24, random_state=42).fit(scaler.transform(values[indices]))
        fitted[key] = scaler, pca
    return fitted


def transform(x, indices, fitted):
    result = {}
    for key, (scaler, pca) in fitted.items():
        values = scaler.transform(x[key][indices])
        if pca is not None:
            values = pca.transform(values)
        result[key] = torch.tensor(values, dtype=torch.float32)
    return result


def train_predict(x, y, train, evaluation, epochs=90, seed=42):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    torch.set_num_threads(2)
    fitted = fit_preprocessing(x, train)
    xt = transform(x, train, fitted)
    xe = transform(x, evaluation, fitted)
    dims = {key: value.shape[1] for key, value in xt.items()}
    model = BottleneckPoreViT(dims, bottleneck_dim=16, dropout=.5, spatial_mask_p=.25)
    counts = np.bincount(y[train], minlength=5)
    if np.any(counts == 0):
        raise ValueError("Every class must occur in the training subset.")
    weights = torch.tensor(counts.sum() / (5 * counts), dtype=torch.float32)
    loss_fn = nn.CrossEntropyLoss(weight=weights, label_smoothing=.10)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.0012, weight_decay=.15)
    target = torch.tensor(y[train], dtype=torch.long)
    model.train()
    for _ in range(epochs):
        order = rng.permutation(len(train))
        for start in range(0, len(order), 32):
            batch = order[start:start+32]
            optimizer.zero_grad()
            loss = loss_fn(model({k: v[batch] for k, v in xt.items()}), target[batch])
            loss.backward()
            optimizer.step()
    model.eval()
    with torch.no_grad():
        return model(xe).softmax(dim=1).numpy()


def section_metrics(y, probabilities, groups):
    sections = np.unique(groups)
    truth, pred = [], []
    for section in sections:
        mask = groups == section
        if len(np.unique(y[mask])) != 1:
            raise ValueError("Provide one section reference label per group.")
        truth.append(y[mask][0])
        pred.append(probabilities[mask].mean(axis=0))
    truth, pred = np.asarray(truth), np.asarray(pred)
    top = np.argsort(-pred, axis=1)
    return dict(sections=len(truth), top1=accuracy_score(truth, top[:, 0]),
                macro_f1=f1_score(truth, top[:, 0], labels=range(5), average="macro", zero_division=0),
                top2_inclusion=float(np.mean(np.any(top[:, :2] == truth[:, None], axis=1))))


def grouped_demo(epochs=90):
    x, y, groups = synthetic_data()
    probabilities = np.zeros((len(y), 5))
    cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    for fold, (train, test) in enumerate(cv.split(np.zeros(len(y)), y, groups)):
        assert set(groups[train]).isdisjoint(groups[test])
        probabilities[test] = train_predict(x, y, train, test, epochs, 42 + 100 * fold)
    return section_metrics(y, probabilities, groups)
