import unittest
import numpy as np
import torch
from pore_system.model import BottleneckPoreViT
from pore_system.workflow import synthetic_data, section_metrics, DIMS


class WorkflowTests(unittest.TestCase):
    def test_shapes(self):
        x, y, groups = synthetic_data(20)
        self.assertEqual(x["ctx"].shape, (60, 1408))
        self.assertEqual(len(np.unique(groups)), 20)

    def test_model(self):
        model = BottleneckPoreViT(DIMS).eval()
        with torch.no_grad():
            out = model({k: torch.zeros(3, d) for k, d in DIMS.items()})
        self.assertEqual(tuple(out.shape), (3, 5))

    def test_metrics(self):
        p = np.eye(5)[[0, 1]]
        result = section_metrics(np.array([0, 1]), p, np.array([2, 3]))
        self.assertEqual(result["top1"], 1)
        self.assertEqual(result["top2_inclusion"], 1)


if __name__ == "__main__":
    unittest.main()

class DescriptorTests(unittest.TestCase):
    def test_population(self):
        from pore_system.descriptors import population_features, shape_summary
        p = population_features([4, 6], [[1, 1], [5, 5]], 10, 10)
        self.assertEqual(len(p), 13)
        self.assertAlmostEqual(p["Pore_Area_Fraction"], .1)
        self.assertEqual(len(shape_summary(np.ones((2, 5)))), 10)

    def test_overlap(self):
        from pore_system.segmentation import overlap_scores
        self.assertEqual(overlap_scores([1, 0], [1, 0])["dice"], 1)
