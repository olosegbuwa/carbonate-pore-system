"""Synthetic segmentation demonstration. No study images are required."""
import numpy as np
from skimage.draw import disk
from pore_system.segmentation import fit_segmenter, segment, overlap_scores
from pore_system.descriptors import population_features


def make_image(seed, size=128):
    rng = np.random.default_rng(seed)
    mask = np.zeros((size, size), dtype=bool)
    for _ in range(24):
        rr, cc = disk(tuple(rng.integers(8, size-8, 2)), rng.integers(2, 7), shape=mask.shape)
        mask[rr, cc] = True
    rgb = np.empty((size, size, 3), dtype=float)
    rgb[:] = [185, 158, 120]
    rgb[mask] = [65, 145, 225]
    rgb += rng.normal(0, 8, rgb.shape)
    return np.clip(rgb, 0, 255).astype('uint8'), mask.astype('uint8')


def run():
    from skimage.measure import regionprops
    train = [make_image(i) for i in range(3)]
    model = fit_segmenter([v[0] for v in train], [v[1] for v in train], pixels_per_class=500)
    image, reference = make_image(100)
    probability, objects = segment(image, model)
    scores = overlap_scores(reference, objects > 0)
    regions = regionprops(objects)
    features = None
    if regions:
        features = population_features([r.area for r in regions],
            [[r.centroid[1], r.centroid[0]] for r in regions], image.shape[1], image.shape[0])
    return image, reference, objects, scores, features


if __name__ == "__main__":
    _, _, objects, scores, features = run()
    print("Synthetic held-out image:", scores, "objects:", int(objects.max()))
    print("Population descriptors:", features)
