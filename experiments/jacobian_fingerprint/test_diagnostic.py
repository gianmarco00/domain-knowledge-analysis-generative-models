"""Fast, dataset-free checks. Run explicitly with pytest."""
from unittest.mock import Mock

import numpy as np
import torch

from domain_knowledge_analysis.regularizers.transformation_fingerprint import TFRegularizer
from run import bootstrap_errors, compare, gram, moments, score


def example():
    x = torch.linspace(.2, .8, 6, dtype=torch.float64).reshape(3, 1, 1, 2)
    transforms = [lambda z: z * .7, lambda z: z + .1]
    ends = torch.stack([t(x) for t in transforms], dim=1)
    scales = (ends-x[:, None]).square().mean((0, 2, 3, 4)).sqrt().view(1, 2, 1)
    return x, transforms, ends, scales


def test_affine_map_at_both_displacements():
    x, _, y, scales = example()
    w = torch.tensor([[.4, 2.], [-1., .5]], dtype=x.dtype)
    r, j = compare(lambda z: z.flatten(1) @ w + .7, x, y, scales)
    torch.testing.assert_close(r, j)
    actual = score(moments(r, j).numpy())
    assert actual["relative_error"] < 1e-13
    assert np.isclose(actual["cosine"], 1.)


def test_quadratic_remainder_and_local_limit():
    x, _, y, scales = example()
    for step in (1., .001):
        d = step * (y-x[:, None])
        r, j = compare(torch.square, x, x[:, None]+d, step * scales)
        torch.testing.assert_close(j, (2*x[:, None]*d).flatten(2)/(step*scales))
        torch.testing.assert_close(r-j, d.square().flatten(2)/(step*scales))


def test_production_response_and_gram():
    class Square(torch.nn.Module):
        def deterministic_forward(self, x):
            return x.square()
    x, ts, y, scales = example()
    for trace in (False, True):
        model = Square().eval()
        reg = TFRegularizer(model, Mock(adapters_enabled=False), (ts, None), x,
                            trace_normalization=trace)
        r, _ = compare(model.deterministic_forward, x, y, scales)
        torch.testing.assert_close(reg.model_response()/reg.input_scales.view(1, -1, 1), r)
        torch.testing.assert_close(reg.gram_matrix(), gram(r, trace=trace))


def test_resamples_images_with_all_their_families():
    x, _, y, scales = example()
    r, j = compare(torch.square, x, y, scales)
    vals = moments(r, j).numpy()
    draws = np.array([[0, 2, 0], [1, 1, 2]])
    np.testing.assert_allclose(bootstrap_errors(vals, draws),
                               [score(vals[indices])["relative_error"] for indices in draws])
