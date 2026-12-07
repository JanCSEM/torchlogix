import math
from typing import Union

import torch
from torch.nn.common_types import _size_2_t, _size_3_t
from torch.nn.modules.utils import _pair, _triple

from ..connections import setup_connections
from ..functional import (
    get_regularization_loss, rescale_weights, apply_luts_export_mode
    )
from .base import LogicBase


PADDING_MODES = ("zeros", "replicate")


def replicate_pad(x, padding):
    """Edge-replicate the trailing ``len(padding)`` axes of ``x`` by ``padding[i]`` on both
    sides (H037). A gather, so it works on any dtype (float activations, packed int64 words,
    int64 node ids of the netlist extractor). A padded cell holds the value of the nearest
    real cell, so a border tap reads a real input instead of a constant 0."""
    n = len(padding)
    for ax, p in zip(range(x.dim() - n, x.dim()), padding):
        if p:
            size = x.shape[ax]
            idx = torch.arange(-p, size + p, device=x.device).clamp_(0, size - 1)
            x = x.index_select(ax, idx)
    return x


def set_padding_mode(model, mode: str) -> int:
    """Set ``padding_mode`` on every conv layer of ``model`` that pads; returns how many."""
    if mode not in PADDING_MODES:
        raise ValueError(f"padding_mode must be one of {PADDING_MODES}, got {mode!r}")
    n = 0
    for m in model.modules():
        if isinstance(m, _LogicConvNd) and any(m.padding):
            m.padding_mode = mode
            n += 1
    return n


class _LogicConvNd(LogicBase):
    """Abstract baseclass for convolutional logic layers.
    This module provides common functionality for 2D and 3D logic convolutional
    layers with differentiable learning.
    
    Args:
        in_dim: Input spatial dimensions ``(depth, height, width)``.
        channels: Number of input channels.
        num_kernels: Number of output logic kernels (analogous to output channels)
        tree_depth: Depth of the binary logic tree. A depth of ``d`` uses
            ``2**d`` leaves per receptive field.
        receptive_field_size: Spatial size (depth, height and width) of the
            receptive field (assumed cubic).
        stride: Convolution stride in all spatial dimensions.
        padding: Padding applied symmetrically to depth, height and width
            before selecting receptive fields (zeros, or the edge value with
            ``padding_mode="replicate"``).
        padding_mode: ``"zeros"`` (default) or ``"replicate"`` (H037: a padded cell
            repeats the nearest real cell).
        dilation: Spacing between receptive-field taps, per axis (int or tuple). A
            kernel of size k spans dilation * (k - 1) + 1 positions. Default 1.
        conv_dimension: Dimension of the convolution (2 or 3).
        device (str): Device to run the layer on ('cpu' or 'cuda').
        grad_factor (float): Gradient scaling factor.
        lut_rank (int): Rank of the LUTs used in the layer.
        parametrization (str): Type of parametrization to use ('raw', 'warp', 'light').
        parametrization_kwargs (dict): Additional keyword arguments for parametrization.
        connections (str): Type of connections to use ('fixed', 'learnable', etc.).
        connections_kwargs (dict): Additional keyword arguments for connections."""

    _lut = None     # H027: backend state, set by torchlogix.backend.set_backend
    _gate_probe = None   # opt-in (fused backend): a tensor whose gradient is the gate-input loss gradient
    gate_probe_user = False   # the layer sets `_gate_probe` (the folded kernel would bypass it)
    _fold_thr = None    # H030: (thresholds, jittered) handed by the FixedBinarization in front
    padding_mode = "zeros"   # H037: "zeros" | "replicate"

    def __init__(
        self,
        in_dim: Union[_size_2_t, _size_3_t, int],
        channels: int = 1,
        num_kernels: int = 16,
        tree_depth: int = None,
        receptive_field_size: Union[_size_2_t, _size_3_t, int] = 2,
        stride: int = 1,
        padding: int = 0,
        dilation: int = 1,
        conv_dimension: int = 2,
        padding_mode: str = "zeros",
        device: str = "cpu",
        grad_factor: float = 1.0,
        lut_rank: int = 2,
        parametrization: str = "raw",
        parametrization_kwargs: dict = None,
        connections: str = "fixed",
        connections_kwargs: dict = None,
    ):
        super().__init__(
            device=device,
            grad_factor=grad_factor,
            lut_rank=lut_rank,
            parametrization=parametrization,
            parametrization_kwargs=parametrization_kwargs,
            connections=connections,
            connections_kwargs=connections_kwargs,
            )
        self.num_kernels = num_kernels
        self.tree_depth = tree_depth
        self.channels = channels
        self.conv_dimension = conv_dimension
        if padding_mode not in PADDING_MODES:
            raise ValueError(f"padding_mode must be one of {PADDING_MODES}, got {padding_mode!r}")
        self.padding_mode = padding_mode
        assert conv_dimension in [2, 3], "conv_dimension must be 2 or 3"
        if conv_dimension == 2:
            self.receptive_field_size = _pair(receptive_field_size)
            self.in_dim = _pair(in_dim)
        else:
            self.receptive_field_size = _triple(receptive_field_size)
            self.in_dim = _triple(in_dim)
        _n = _pair if conv_dimension == 2 else _triple
        assert all(st <= rf for st, rf in zip(_n(stride), self.receptive_field_size)), (
            f"Stride ({stride}) cannot be larger than "
            f"receptive field size ({receptive_field_size}) on any axis"
        )

        # Per-axis, like in_dim and receptive_field_size already are. A scalar is
        # broadcast, so existing callers are unaffected. Needed for degenerate-axis
        # stacks: a (1, k_t) temporal kernel over (B, C, 1, T) requires padding
        # (0, p) -- a scalar pads BOTH axes and turns the height-1 axis into k_t.
        self.stride = _n(stride)
        self.padding = _n(padding)
        # Per-axis like stride/padding: spacing between receptive-field taps (see
        # FixedConvConnections). Output size follows torch.nn.Conv's formula.
        self.dilation = _n(dilation)
        self.tree_weights = self._init_weights()
        self.connections = self._init_connections()
        self.kernel_positions = [
            (d + 2 * pad - dil * (rfs - 1) - 1) // st + 1
            for d, pad, rfs, st, dil in zip(self.in_dim, self.padding,
                                            self.receptive_field_size, self.stride,
                                            self.dilation)
        ]
        self.n_kernel_positions = math.prod(self.kernel_positions)


    def _pad(self, x):
        """Zero-pad the spatial axes only, per axis.

        F.pad consumes pairs from the LAST dimension backwards, so the spatial
        padding must be reversed. The channel axis is left out of the tuple
        entirely rather than padded by an explicit (0, 0).

        ⚠ This also fixes 3-D: the previous 6-tuple (p,p,p,p,0,0) applied to a 5-D
        tensor padded W and H by p and the DEPTH axis by 0, while kernel_positions
        assumed depth was padded too. Any LogicConv3d with padding > 0 therefore
        disagreed with its own output shape.
        """
        if not any(self.padding):
            return x
        if self.padding_mode == "replicate":
            return replicate_pad(x, self.padding)
        pad = []
        for p in reversed(self.padding):
            pad.extend((p, p))
        return torch.nn.functional.pad(x, tuple(pad), mode="constant", value=0)

    def _init_weights(self):
        # Initialize tree weights using parametrization
        tree_weights = torch.nn.ParameterList()
        for i in reversed(range(self.tree_depth)):
            # each tree level has lut_rank**i nodes per kernel
            level_weights = torch.nn.Parameter(torch.stack(
                [
                    self.parametrization.init_weights(
                        self.num_kernels, 
                        self.device
                    ) for _ in range(self.lut_rank**i)
                ]
            ))
            tree_weights.append(level_weights)
        return tree_weights

    def _init_connections(self):
         # Setup connections
        self.connections = setup_connections(
            structure="conv",
            connections=self.connections,
            lut_rank=self.lut_rank,
            device=self.device,
            in_dim=self.in_dim,
            channels=self.channels,
            num_kernels=self.num_kernels,
            tree_depth=self.tree_depth,
            receptive_field_size=self.receptive_field_size,
            conv_dimension=self.conv_dimension,
            stride=self.stride,
            padding=self.padding,
            dilation=self.dilation,
            **self.connections_kwargs
        )
        return self.connections

    def forward(self, x):
        """Applies the logic convolution to the input.

        The forward pass proceeds as follows:

        1. Optionally pad the input spatially.
        2. Select all receptive-field positions for the first tree level using
           precomputed index tensors.
        3. For each tree level:
            a. Sample or select LUT weights for all nodes at that level.
            b. Apply binary logic operations to the child activations,
               reducing them up the tree.
        4. Reshape the final per-kernel outputs into a 4D tensor of shape
           ``(batch_size, num_kernels, out_height, out_width)``.

        Args:
            x: Input tensor of shape ``(batch_size, channels, height, width)``.

        Returns:
            Tensor of shape ``(batch_size, num_kernels, out_height, out_width)``,
            where ``out_height`` and ``out_width`` are determined by the
            convolution parameters:

            * ``out_height = (in_height + 2 * padding - dilation * (receptive_field_size - 1) - 1) // stride + 1``
            * ``out_width  = (in_width  + 2 * padding - dilation * (receptive_field_size - 1) - 1) // stride + 1``.
        """
        if self.export_mode:
            return self._forward_export_mode(x)
        if self._lut is not None:           # H027: lut_backend / eval_backend dispatch
            from ..kernels.dispatch import conv_forward
            return conv_forward(self, x)
        return self._forward_torch(x)

    def _forward_torch(self, x):
        """The reference path (backend "torch"); `forward` documents it."""
        x = self._pad(x)
        # First level tree indices
        x = self.connections(x, 0)
        # Process first level with einsum contraction
        # b=batch, c=channels, s=spatial, f=features, k=num_basis/16
        x = self.parametrization.forward(
            x, self.tree_weights[0], self.training,
            contraction='fc,bcsf->bcsf'
        )
        return self._reduce_levels(x)

    def _reduce_levels(self, x):
        """Tree levels 1 to ``tree_depth - 1`` on the level-0 output, then the reshape to maps.

        Args:
            x: Output of the first tree level, ``(batch_size, num_kernels, positions, 2 ** (tree_depth - 1))``
                with the leaf index last.

        Returns:
            Tensor of shape ``(batch_size, num_kernels, out_height, out_width)``. With ``tree_depth`` 1 there is no
            level to apply and only the reshape runs.
        """
        for level in range(1, self.tree_depth):
            x = self.connections(x, level)
            x = x.movedim(-2, 1)
            x = self.parametrization.forward(
                x, self.tree_weights[level], self.training,
                contraction='fc,bcsf->bcsf'
            )
        # Reshape flattened output
        return x.view(x.shape[0], x.shape[1], *self.kernel_positions)


    def _forward_export_mode(self, x):

        # Padding
        x = self._pad(x)

        # First level
        x = self.connections(x, 0)
        a, b = x[:, 0], x[:, 1]

        lut_ids_bc = getattr(self, f'_export_lut_ids_L0')

        x = apply_luts_export_mode(a, b, lut_ids_bc)

        # Remaining levels
        for level in range(1, self.tree_depth):
            x = self.connections(x, level)
            a, b = x[..., 0, :], x[..., 1, :]
            lut_ids_bc = getattr(self, f'_export_lut_ids_L{level}')

            x = apply_luts_export_mode(a, b, lut_ids_bc)

        x = x.reshape(x.shape[0], x.shape[1], *self.kernel_positions)

        return x


    def get_luts_and_ids(self):
        """Computes the most probable LUT and its ID for each neuron.

        Returns:
            Tuple[List[List[torch.Tensor]], List[List[torch.Tensor]]]:
                - ``tree_luts``: Nested list of Boolean tensors (truth tables)
                - ``tree_ids``: Nested list of integer tensors (LUT IDs)
        """
        tree_ids = []
        tree_luts = []
        for level in range(self.tree_depth):
            level_ids = []
            level_luts = []
            for w in self.tree_weights[level]:
                luts, ids = self.parametrization.get_luts_and_ids(w)
                level_ids.append(ids)
                level_luts.append(luts)
            tree_ids.append(level_ids)
            tree_luts.append(level_luts)
        return tree_luts, tree_ids
    
    def get_luts(self):
        """Computes the most probable LUT for each neuron.

        Returns:
           List[List[torch.Tensor]]: Nested list of Boolean tensors (LUTs)
        """
        tree_luts = []
        for level in range(self.tree_depth):
            level_luts = []
            for w in self.tree_weights[level]:
                luts = self.parametrization.get_luts(w)
                level_luts.append(luts)
            tree_luts.append(level_luts)
        return tree_luts
    
    def get_regularization_loss(self, regularizer: str):
        reg_loss = 0.0
        for w in self.tree_weights:
            reg_loss += get_regularization_loss(w, regularizer)
        return reg_loss
    
    def rescale_weights(self, method):
        for w in self.tree_weights:
            rescale_weights(w, method)

    def set_export_mode(self, enabled: bool = True):
        self.eval()
        self.export_mode = enabled

        if enabled:
            _, tree_ids = self.get_luts_and_ids()

            for level_idx, level_ids in enumerate(tree_ids):
                stacked = torch.stack(level_ids)  # (lut_rank**i, num_kernels)
                # shape: (num_kernels, spatial, n_nodes) — broadcasts over any batch dim
                stacked = stacked.T.unsqueeze(-2)
                stacked = stacked.expand(-1, self.n_kernel_positions, -1)
                self.register_buffer(f'_export_lut_ids_L{level_idx}',
                                    stacked, persistent=True)
        else:
            buffers_to_delete = [name for name in self._buffers.keys()
                                if name.startswith('_export_lut')]
            for name in buffers_to_delete:
                delattr(self, name)

    def _get_export_lut_ids(self, level):
        return getattr(self, f'_export_lut_ids_L{level}')


class LogicConv2d(_LogicConvNd):
    """2D convolutional layer with differentiable logic operations.

    This layer implements a 2D convolution where each output location is
    computed by evaluating a learned logic tree over a receptive field.
    Instead of linear filters, it uses a binary tree of differentiable
    logic operations (LUTs) applied to selected positions in the receptive
    field, per kernel and per spatial location.
    """
    def __init__(
        self,
        in_dim: Union[_size_2_t, int],
        channels: int = 1,
        num_kernels: int = 16,
        tree_depth: int = None,
        receptive_field_size: Union[_size_2_t, int] = 2,
        stride: int = 1,
        padding: int = 0,
        dilation: int = 1,
        device: str = "cpu",
        grad_factor: float = 1.0,
        lut_rank: int = 2,
        parametrization: str = "raw",
        parametrization_kwargs: dict = None,
        connections: str = "fixed",
        connections_kwargs: dict = None,
        padding_mode: str = "zeros",
    ):
        super().__init__(
            in_dim=in_dim,
            channels=channels,
            num_kernels=num_kernels,
            tree_depth=tree_depth,
            receptive_field_size=receptive_field_size,
            stride=stride,
            padding=padding,
            dilation=dilation,
            padding_mode=padding_mode,
            conv_dimension=2,
            device=device,
            grad_factor=grad_factor,
            lut_rank=lut_rank,
            parametrization=parametrization,
            parametrization_kwargs=parametrization_kwargs,
            connections=connections,
            connections_kwargs=connections_kwargs,
        )


class LogicConv3d(_LogicConvNd):
    """3D convolutional layer with differentiable logic operations.

    This layer implements a 3D convolution where each output location is
    computed by evaluating a learned logic tree over a receptive field.
    Instead of linear filters, it uses a binary tree of differentiable
    logic operations (LUTs) applied to selected positions in the receptive
    field, per kernel and per spatial location.
    """
    def __init__(
        self,
        in_dim: Union[_size_3_t, int],
        channels: int = 1,
        num_kernels: int = 16,
        tree_depth: int = None,
        receptive_field_size: Union[_size_3_t, int] = 2,
        stride: int = 1,
        padding: int = 0,
        dilation: int = 1,
        device: str = "cpu",
        grad_factor: float = 1.0,
        lut_rank: int = 2,
        parametrization: str = "raw",
        parametrization_kwargs: dict = None,
        connections: str = "fixed",
        connections_kwargs: dict = None,
        padding_mode: str = "zeros",
    ):
        super().__init__(
            in_dim=in_dim,
            channels=channels,
            num_kernels=num_kernels,
            tree_depth=tree_depth,
            receptive_field_size=receptive_field_size,
            stride=stride,
            padding=padding,
            dilation=dilation,
            padding_mode=padding_mode,
            conv_dimension=3,
            device=device,
            grad_factor=grad_factor,
            lut_rank=lut_rank,
            parametrization=parametrization,
            parametrization_kwargs=parametrization_kwargs,
            connections=connections,
            connections_kwargs=connections_kwargs,
        )
