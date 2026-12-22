"""Fast, reproducible PyTorch operations in 1 to 4 dimensions, for NVIDIA and Apple GPUs.

Each operation picks one of several implementations, PyTorch's own included, from its arguments and the
hardware (see ndtorch.rules).
"""
from .conv import conv_nd
from .cudnn_tuned import is_channels_last, to_channels_last
from .convert import convert
from .fused import fuse
from .filters import gaussian_blur_nd, max_filter_nd
from .geometry import affine_grid_nd, plane_rotation, random_rotation
from .layers import (BatchNorm1d, BatchNorm2d, BatchNorm3d, BatchNormNd, Conv1d, Conv2d, Conv3d, ConvNd,
                     MaxPoolNd, UpsampleNearestNd, global_mean, max_pool_nd, pad_nd, upsample_nearest_nd)
from .sample import grid_sample_nd, take_nd

__all__ = ["convert", "fuse", "conv_nd",
           "is_channels_last", "to_channels_last", "pad_nd", "max_pool_nd", "upsample_nearest_nd", "global_mean",
           "grid_sample_nd", "take_nd", "affine_grid_nd", "random_rotation", "plane_rotation",
           "gaussian_blur_nd", "max_filter_nd",
           "Conv1d", "Conv2d", "Conv3d", "ConvNd", "BatchNorm1d", "BatchNorm2d", "BatchNorm3d", "BatchNormNd",
           "MaxPoolNd", "UpsampleNearestNd"]

try:
    from ._version import version as __version__   # written from the git tag when the package is built
except ImportError:
    __version__ = "0.0.0"
