import unittest

import torch

from experiment import Network, dataset, GAIN
from misalignment_ablation import DisplacedNetwork


class SynapseTests(unittest.TestCase):
    def test_same_initial_response(self):
        source = Network("nano", 3101)
        for method in ("fixed", "budget", "independent"):
            other = Network(method, 3101)
            torch.testing.assert_close(
                source.sites(), other.sites(), atol=1e-5, rtol=1e-5
            )
            torch.testing.assert_close(source.sign, other.sign)
            torch.testing.assert_close(source.out.weight, other.out.weight)

    def test_trainable_count(self):
        for method in ("nano", "budget", "independent"):
            model = Network(method, 3101)
            n = sum(p.numel() for p in model.parameters() if p.requires_grad)
            self.assertEqual(n, 9754)

    def test_resource_constraint(self):
        model = Network("budget", 3102)
        with torch.no_grad():
            model.allocation.normal_()
        mass = model.allocation.softmax(-1).sum(-1)
        torch.testing.assert_close(mass, torch.ones_like(mass))
        self.assertTrue(torch.all(model.sites() <= GAIN + 1.0e-6))
        self.assertFalse(model.location.requires_grad)

    def test_location_receives_gradient(self):
        model = Network("nano", 3103)
        probs = torch.tensor([0.8, 0.1, 0.1])

        def sample():
            return model(torch.ones(4, 64), probs, torch.Generator().manual_seed(42))

        output = sample()
        torch.testing.assert_close(output, sample())
        output.square().sum().backward()
        grad = model.location.grad
        self.assertTrue(torch.isfinite(grad).all())
        self.assertGreater(grad.abs().sum().item(), 0)

    def test_zero_displacement_and_frozen_parameters(self):
        model = DisplacedNetwork("nano", 3104)
        before = model.location.detach().clone()
        model.displacement = 0.0
        torch.testing.assert_close(model.sites(), Network("nano", 3104).sites())
        original = model.sites().detach()
        model.displacement = 0.2
        self.assertFalse(torch.allclose(original, model.sites()))
        torch.testing.assert_close(before, model.location)

    def test_disjoint_splits(self):
        _, ids = dataset()
        self.assertEqual(
            [len(ids[k]) for k in ("train", "validation", "test")], [800, 300, 450]
        )
        self.assertEqual(len(set().union(*ids.values())), 1550)


if __name__ == "__main__":
    unittest.main()
