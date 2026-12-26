# Copyright (c) 2023 OMRON SINIC X Corporation
# Author: Shuwa Miura, Kazumi Kasaura
# Source: omron-sinicx/action-constrained-RL-benchmark, alpha_distribution.py
# Commit: c6c09f8c22740c40b573f7e04afd37288cb0b31e
# License: ../licenses/SAlpha-MIT.txt

import numpy as np
import torch as th
from torch.special import erfc

sqrt2 = np.sqrt(2.)
log2 = np.log(2.)
sqrtpi = np.sqrt(np.pi)
sqrt2pi = sqrt2*sqrtpi
lgsqrt2pi = np.log(sqrt2pi)
lg2sqrtpi = np.log(2*sqrtpi)

LOG_STD_MAX = 2
# LOG_PROB_MAX = 1e6

def radial_integral_gaussian(means, log_std, centers, v, epsilon:float = 1e-300):
    # calculate integration of gaussian distribution
    
    dtp=means.dtype
    log_std=log_std.to(th.float64)
    v=v.to(th.float64)
    dim = means.shape[1]
    std = log_std.exp()
    a = v / std / sqrt2
    b = (centers-means).to(th.float64) / std / sqrt2
    A = a.norm(dim=1)
    na = a / A[:,None]
    B = (na*b).sum(dim=1)
    Cross = na[:,:,None]*b[:,None,:]-b[:,:,None]*na[:,None,:]
    C = 1./2. * Cross.square().sum(dim=(1,2)) # C = (b*b).sum(axis=1) - B*B

    log_prob = dim*th.log(v.norm(dim=1)+epsilon) - log_std.sum(dim=1) - dim*lgsqrt2pi - C
    IA = A**-1
    BA = IA*B
    D = IA*th.exp(-(A+B)**2)
    # Equivalent to erf(x)-1, without subtracting two nearly equal values.
    E = -sqrtpi * erfc(A+B)
    if dim == 1:
        log_prob += th.log(-IA*E + epsilon) - log2
    elif dim == 2:
        log_prob += th.log(IA*D + IA*BA * E + epsilon) - log2
    elif dim == 3:
        log_prob += th.log(2 * IA*(IA-BA)*D - IA*(2 * BA ** 2 + IA**2) * E + epsilon) - 2 * log2
    elif dim == 4:
        log_prob += th.log(2 * IA*(IA**2 + 1 - BA + BA**2)*D + IA*BA*(2 * BA ** 2 + 3*IA**2) * E + epsilon) - 2 * log2
    elif dim == 5:
        log_prob += th.log((6 * IA**3 + 4*IA - 10 * IA**3*BA - 4 * IA*BA + 4*IA*BA**2-4*IA*BA**3)*D - (3*IA**5+ 12 * IA**3*BA ** 2 + 4*IA*BA**4) * E + epsilon) - 3 * log2
    elif dim == 6:
        log_prob += th.log(2*IA*(2 + (2+9*IA**2)*BA**2-(2+7*IA**2)*BA+4*IA**2-2*BA**3+2*BA**4+4*IA**4) * D + IA*BA*(4*BA**4+20*IA**2*BA**2+15*IA**4) * E + epsilon) - 3 * log2
    else:
        raise ValueError("We do not implemented for this action space dimension")
     
    return log_prob.to(dtp)

