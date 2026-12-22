import numpy as np
from scipy.spatial import cKDTree

SHAPES = ("Solidity", "Extent", "Formfactor", "Compactness", "Aspect_Ratio")


def shape_summary(values):
    """Summarise per-object shape values as medians and interquartile ranges."""
    values = np.asarray(values, dtype=float)
    if values.ndim != 2 or values.shape[1] != 5:
        raise ValueError("Expected one row per object and five shape columns.")
    result = {}
    for i, name in enumerate(SHAPES):
        v = values[:, i]
        v = v[np.isfinite(v)]
        result[name + "_Median"] = float(np.median(v)) if len(v) else np.nan
        result[name + "_IQR"] = float(np.percentile(v, 75)-np.percentile(v, 25)) if len(v) else np.nan
    return result


def population_features(areas, xy, width, height):
    """Compute 13 population descriptors from pixel areas and (column, row) centroids."""
    a = np.asarray(areas, float)
    xy = np.asarray(xy, float)
    if width <= 0 or height <= 0 or xy.shape != (len(a), 2):
        raise ValueError("Invalid image dimensions or centroid array.")
    if np.any(a <= 0) or not np.isfinite(a).all() or not np.isfinite(xy).all():
        raise ValueError("Areas must be positive and all inputs finite.")
    if np.any(xy < 0) or np.any(xy[:, 0] >= width) or np.any(xy[:, 1] >= height):
        raise ValueError("Centroids must lie inside the image.")
    n = len(a)
    if not n:
        raise ValueError("At least one object is required.")
    total = width * height
    p50, p90 = np.percentile(a, [50, 90])
    counts = np.bincount((xy[:, 1] >= height/2).astype(int)*2 +
                         (xy[:, 0] >= width/2).astype(int), minlength=4)
    p = counts[counts > 0] / n
    gx = np.minimum((xy[:, 0] * 4 / width).astype(int), 3)
    gy = np.minimum((xy[:, 1] * 4 / height).astype(int), 3)
    grid = np.bincount(4*gy+gx, minlength=16)
    nn_med = nn_cv = nn_ratio = np.nan
    if n >= 2:
        d = cKDTree(xy).query(xy, k=2)[0][:, 1]
        nn_med = np.median(d) / np.sqrt(total/n)
        nn_cv = np.std(d)/np.mean(d) if np.mean(d) > 0 else 0.
        nn_ratio = np.mean(d)/(0.5*np.sqrt(total/n))
    return dict(Log_Pore_Count=np.log1p(n), Pore_Area_Fraction=a.sum()/total,
        Median_Pore_Area_Fraction=p50/total, Area_CV=a.std()/a.mean(),
        Area_P90_P50_Ratio=p90/p50, Largest_Pore_Area_Share=a.max()/a.sum(),
        Top10Pct_Pore_Area_Share=np.sort(a)[-max(1, int(np.ceil(.1*n))):].sum()/a.sum(),
        NN_Median_Normalized=nn_med, NN_CV=nn_cv, NN_Mean_CSR_Ratio=nn_ratio,
        Quadrant_Count_Entropy=-np.sum(p*np.log(p))/np.log(4),
        Grid4x4_Count_Dispersion=grid.var()/grid.mean(),
        Grid4x4_Occupied_Fraction=np.mean(grid > 0))
