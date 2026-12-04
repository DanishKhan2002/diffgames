#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Sun Nov 29 21:04:09 2026

@author: danish
"""
from importlib.metadata import PackageNotFoundError, version

from .games import (
    BilinearGame,
    DiracGAN,
    Forsaken,
    QuadraticGame,
    ZeroSumGame,
)
from .optim import (
    ConsensusOptimization,
    Extragradient,
    GameOptimizer,
    HamiltonianGD,
    OGDA,
    SGA,
    SimGDA,
)

try:
    __version__ = version("diffgames")
except PackageNotFoundError:
    __version__ = "0.0.0.dev0"

__all__ = [
    "__version__",
    "ZeroSumGame",
    "BilinearGame",
    "QuadraticGame",
    "DiracGAN",
    "Forsaken",
    "GameOptimizer",
    "SimGDA",
    "Extragradient",
    "OGDA",
    "ConsensusOptimization",
    "SGA",
    "HamiltonianGD",
]