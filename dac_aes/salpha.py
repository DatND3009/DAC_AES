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

def _radial_gaussian_2d(means, log_std, centers, direction, radius, log_radius, epsilon):
    scaled = direction / log_std.exp() / sqrt2
    scale = th.hypot(scaled[:, 0], scaled[:, 1])
    normal = scaled / scale[:, None]
    offset = (centers-means) / log_std.exp() / sqrt2
    A = radius * scale
    B = (normal*offset).sum(-1)
    C = (normal[:, 0]*offset[:, 1]-normal[:, 1]*offset[:, 0]).square()
    z = A+B
    weight = (-B).clamp_min(0)
    forward_z = A-weight
    exponent = -forward_z.square()
    log_tail = lg2sqrtpi + th.special.log_ndtr(-sqrt2*forward_z)
    pivot = th.maximum(exponent, log_tail+weight.log1p()).detach()
    forward_log = pivot + (th.exp(exponent-pivot)+weight*th.exp(log_tail-pivot)).log()
    behind = B.clamp_min(0)
    tail_z = A+behind
    central_factor = 1-sqrtpi*behind.clamp_max(8)*th.special.erfcx(tail_z.clamp_max(8))
    inverse_square = (sqrt2*tail_z.clamp_min(8)).reciprocal().square()
    # Twelve levels of Laplace's continued fraction, in Horner form.
    numerator = 1+inverse_square*(75+inverse_square*(1926+inverse_square*(20370+inverse_square*(82845+89055*inverse_square))))
    denominator = 1+inverse_square*(78+inverse_square*(2145+inverse_square*(25740+inverse_square*(135135+inverse_square*(270270+135135*inverse_square)))))
    remainder = inverse_square*numerator/denominator
    large = tail_z > 8
    tail_A = th.where(large, A, 1.)
    tail_B = th.where(large, behind, 1.)
    tail_factor = (tail_A+tail_B*remainder)/tail_z.clamp_min(8)
    factor = th.where(large, tail_factor, central_factor)
    backward_log = -tail_z.square()+factor.log()
    log_integral = th.where(B < 0, forward_log, backward_log)
    log_integral = th.logaddexp(log_integral, np.log(epsilon)+2*(log_radius+scale.log()))
    return (-log_std.sum(-1)-2*lgsqrt2pi-C-2*scale.log()+log_integral-log2)


def radial_integral_gaussian(means, log_std, centers, v, epsilon:float = 1e-300,
                             *, direction=None, radius=None, log_radius=None):
    # calculate integration of gaussian distribution
    
    dtp=means.dtype
    log_std=log_std.to(th.float64)
    v=v.to(th.float64)
    dim = means.shape[1]
    if dim == 2:
        if direction is None:
            radius = th.hypot(v[:, 0], v[:, 1])
            direction = v/radius[:, None]
            log_radius = radius.log()
        return _radial_gaussian_2d(means.double(), log_std, centers.double(), direction,
                                   radius, log_radius, epsilon).to(dtp)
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

