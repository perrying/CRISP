"""CRISP: Cluster-and-Refine Superpixels, and its differentiable counterpart SoftCRISP."""
from ._grid import cell_size
from .hard import crisp
from .soft import SoftCRISP, assignment_to_label, cluster_features, pixel_features

__all__ = ['crisp', 'SoftCRISP', 'cell_size', 'assignment_to_label', 'cluster_features', 'pixel_features']
