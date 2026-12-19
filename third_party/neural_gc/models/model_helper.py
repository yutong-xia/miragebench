# Source: https://github.com/iancovert/Neural-GC, commit c3263d40433aaf3acc94c27a0c1abf9b8e9fcedf, path models/model_helper.py
# Local changes: attribution header only; upstream body unchanged.
import torch.nn as nn


def activation_helper(activation, dim=None):
    if activation == 'sigmoid':
        act = nn.Sigmoid()
    elif activation == 'tanh':
        act = nn.Tanh()
    elif activation == 'relu':
        act = nn.ReLU()
    elif activation == 'leakyrelu':
        act = nn.LeakyReLU()
    elif activation is None:
        def act(x):
            return x
    else:
        raise ValueError('unsupported activation: %s' % activation)
    return act
