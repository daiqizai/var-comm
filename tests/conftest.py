"""Keep small CPU matrix tests independent of the host's core count."""
import torch


def pytest_sessionstart(session):
    torch.set_num_threads(2)
    torch.manual_seed(20261226)
