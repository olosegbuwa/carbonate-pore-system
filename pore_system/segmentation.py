import numpy as np
from scipy import ndimage
from sklearn.ensemble import RandomForestClassifier
from skimage.feature import multiscale_basic_features


def pixel_features(rgb):
    """Extract multiscale intensity, edge and texture features from uint8 RGB."""
    rgb = np.asarray(rgb)
    if rgb.ndim != 3 or rgb.shape[-1] != 3 or rgb.dtype != np.uint8:
        raise ValueError("Expected an H by W by 3 uint8 RGB image.")
    return multiscale_basic_features(
        rgb.astype(np.float32) / 255, intensity=True, edges=True,
        texture=True, sigma_min=1, sigma_max=4, num_sigma=3, channel_axis=-1)


def fit_segmenter(images, masks, pixels_per_class=10000, seed=20261025):
    rng = np.random.default_rng(seed)
    xs, ys = [], []
    for rgb, mask in zip(images, masks, strict=True):
        feat = pixel_features(rgb)
        mask = np.asarray(mask)
        if mask.shape != rgb.shape[:2] or not np.isin(mask, [0, 1]).all():
            raise ValueError("Masks must match image dimensions and contain 0 or 1.")
        selected = []
        for label in (0, 1):
            candidates = np.flatnonzero(mask.ravel() == label)
            selected.extend(rng.choice(candidates, pixels_per_class, replace=False))
        selected = np.asarray(selected)
        xs.append(feat.reshape(-1, feat.shape[-1])[selected])
        ys.append(mask.ravel()[selected])
    model = RandomForestClassifier(n_estimators=80, max_depth=18,
        min_samples_leaf=2, max_features="sqrt", random_state=seed, n_jobs=-1)
    return model.fit(np.concatenate(xs), np.concatenate(ys))


def segment(rgb, model, threshold=.70, min_area=25):
    feats = pixel_features(rgb)
    pos = list(model.classes_).index(1)
    prob = model.predict_proba(feats.reshape(-1, feats.shape[-1]))[:, pos].reshape(rgb.shape[:2])
    labels, n = ndimage.label(prob >= threshold, structure=np.ones((3, 3)))
    sizes = np.bincount(labels.ravel(), minlength=n + 1)
    keep = sizes >= min_area
    keep[0] = False
    return prob, ndimage.label(keep[labels], structure=np.ones((3, 3)))[0]


def overlap_scores(reference, predicted):
    a, b = np.asarray(reference, bool), np.asarray(predicted, bool)
    if a.shape != b.shape:
        raise ValueError("Mask shapes differ.")
    intersection = np.count_nonzero(a & b)
    total = a.sum() + b.sum()
    union = np.count_nonzero(a | b)
    return dict(dice=2 * intersection / total if total else 1.,
                iou=intersection / union if union else 1.)
