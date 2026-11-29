import torch

import askphoto


def test_package_imports_with_version():
    assert askphoto.__version__ == "0.1.0"


def test_torch_computes_on_cpu():
    x = torch.ones(4, 4)
    assert torch.equal(x @ x, torch.full((4, 4), 4.0))
