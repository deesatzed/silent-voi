"""Silent-VOI: Budgeted Two-Phase Foundation-Model Discovery and Value-of-Information Triage
for Rare Functional Synonymous & Non-Protein-Altering RNA Variants.
"""

# Load PyTorch before LightGBM/ViennaRNA to avoid macOS arm64 dual-libomp collisions.
try:
    import torch as _torch  # noqa: F401
except ImportError:
    pass

__version__ = "1.0.0"
