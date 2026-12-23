import torch
import torch.nn.functional as F


def _to_tuple(v, n):
    if isinstance(v, tuple):
        return v
    return (v,) * n


class OrPooling2d(torch.nn.Module):
    """Logic gate based pooling layer."""

    # H027: the LogicConv2d that evaluates this pool inside its own kernel (set by
    # torchlogix.backend.set_backend); None = this module pools.
    _absorbed_by = None
    _lut_req = None         # backend requested by set_backend (reach test)
    _lut_ran = None         # "absorbed" | "torch": what the last forward did

    def __init__(self, kernel_size, stride, padding=0, export_mode=False,
                 ceil_mode=False):
        super(OrPooling2d, self).__init__()
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.export_mode = export_mode
        # ceil_mode keeps the ragged final window instead of discarding it, matching
        # F.max_pool*d. Needed for time axes that do not divide evenly: a 375-long
        # axis pooled by 4 is 94 windows with ceil and 93 without, and dropping that
        # window silently shortens the receptive field of every layer above it.
        self.ceil_mode = ceil_mode

    def forward(self, x):
        """Pool using logical OR (export) or max pooling (normal)."""
        if self.export_mode:
            return self._torch_or_bool(x)

        assert x.dim() == 4, "Input tensor must be 4d"

        if self._absorbed_by is not None:
            from ..kernels.dispatch import pool_absorbed
            if pool_absorbed(self):
                self._lut_ran = "absorbed"
                return x
        self._lut_ran = "torch"

        return F.max_pool2d(
            x.float(),
            kernel_size=self.kernel_size,
            stride=self.stride,
            padding=self.padding,
            ceil_mode=self.ceil_mode,
        )

    def _torch_or_bool(self, x):
        kh, kw = _to_tuple(self.kernel_size, 2)
        sh, sw = _to_tuple(self.stride, 2)
        ph, pw = _to_tuple(self.padding, 2)

        x = F.pad(x, (pw, pw, ph, ph), value=False)
        x = x.unfold(2, kh, sh).unfold(3, kw, sw).flatten(-2)  # (n, c, out_h, out_w, kh*kw)

        result = x[..., 0]
        for i in range(1, x.shape[-1]):
            result = result | x[..., i]
        return result 


    def set_export_mode(self, export_mode: bool = True):
        """Set export mode for the layer."""
        self.eval()
        self.export_mode = export_mode


class LearnedOrAndPooling2d(torch.nn.Module):
    """Window pool whose type per channel is learned: soft = sigma(theta) max + (1 - sigma(theta)) min, hard = OR or AND.

    This is not an `OrPooling2d` (no isinstance check for the OR pool may read it as one). A conv layer whose
    backend can evaluate the pool inside its kernel absorbs it (`_absorbed_by`); otherwise `forward` pools in torch.
    The type of a channel is OR where theta >= 0 and AND where theta < 0. Once `freeze` is called theta no longer
    trains and the module always uses the hard type.
    """

    _absorbed_by = None
    _lut_req = None         # backend requested by set_backend
    _lut_ran = None         # "absorbed" | "torch": what the last forward did
    learned = True

    def __init__(self, channels, kernel_size, stride, padding=0, ceil_mode=False, init=4.0):
        """Build the pool.

        channels: number of pooled channels (one theta each)
        kernel_size: window size, as `F.max_pool2d`
        stride: window stride
        padding: padding
        ceil_mode: keep the ragged final window
        init: initial theta of every channel (> 0 starts as an OR)
        """
        super().__init__()
        self.channels = channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.ceil_mode = ceil_mode
        self.export_mode = False
        self.theta = torch.nn.Parameter(torch.full((channels,), float(init)))
        self.register_buffer("frozen", torch.zeros((), dtype=torch.uint8))
        self._frozen = False        # host copy of the buffer: read inside CUDA-graph capture, where a device read is illegal
        self.register_load_state_dict_post_hook(_sync_frozen)

    def is_frozen(self) -> bool:
        """Whether the pool has been frozen."""
        return self._frozen

    @torch.no_grad()
    def freeze(self) -> None:
        """Stop training theta: from now on the pool is its hard (OR / AND) form in every mode."""
        self.frozen.fill_(1)
        self._frozen = True
        self.theta.requires_grad_(False)
        self.theta.grad = None

    def and_channels(self) -> torch.Tensor:
        """Bool (channels,): the channels whose hard type is AND (theta < 0)."""
        return (self.theta < 0).detach()

    def mix(self) -> torch.Tensor:
        """Soft weight sigma(theta) of the window maximum, (channels,)."""
        return torch.sigmoid(self.theta)

    def use_hard(self) -> bool:
        """Whether this module's own torch forward computes the hard type."""
        return (not self.training) or self.is_frozen()

    def torch_pool(self, x, hard):
        """Pool `x` in torch: the soft mixture of window max and min, or the hard type per channel.

        x: (B, C, H, W) float
        hard: use OR / AND by the sign of theta instead of the soft mixture
        """
        kw = dict(kernel_size=self.kernel_size, stride=self.stride, padding=self.padding, ceil_mode=self.ceil_mode)
        hi = F.max_pool2d(x, **kw)
        lo = -F.max_pool2d(-x, **kw)
        if hard:
            return torch.where(self.and_channels()[None, :, None, None], lo, hi)
        s = self.mix()[None, :, None, None]
        return s * hi + (1.0 - s) * lo

    def forward(self, x):
        """Pool, unless the preceding conv already did."""
        if self.export_mode:
            raise ValueError("LearnedOrAndPooling2d has no export form: the RTL and FINN exports support the OR pool only")
        assert x.dim() == 4, "Input tensor must be 4d"
        if self._absorbed_by is not None:
            from ..kernels.dispatch import pool_absorbed
            if pool_absorbed(self):
                self._lut_ran = "absorbed"
                return x
        self._lut_ran = "torch"
        return self.torch_pool(x.float(), self.use_hard())

    def set_export_mode(self, export_mode: bool = True):
        """Refuse export: this pool has no RTL or FINN form."""
        if export_mode:
            raise ValueError("LearnedOrAndPooling2d has no export form: the RTL and FINN exports support the OR pool only")

    def extra_repr(self):
        return f"channels={self.channels}, kernel_size={self.kernel_size}, stride={self.stride}"


def _sync_frozen(module, _incompatible):
    """After a state dict load: the host flag follows the loaded buffer, and theta trains exactly when the pool is not frozen."""
    module._frozen = bool(module.frozen.item())
    module.theta.requires_grad_(not module._frozen)


class OrPooling3d(torch.nn.Module):
    """Logic gate based pooling layer."""

    def __init__(self, kernel_size, stride, padding=0, export_mode=False,
                 ceil_mode=False):
        super(OrPooling3d, self).__init__()
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.export_mode = export_mode
        # ceil_mode keeps the ragged final window instead of discarding it, matching
        # F.max_pool*d. Needed for time axes that do not divide evenly: a 375-long
        # axis pooled by 4 is 94 windows with ceil and 93 without, and dropping that
        # window silently shortens the receptive field of every layer above it.
        self.ceil_mode = ceil_mode

    def forward(self, x):

        if self.export_mode:
            return self._torch_or_pool(x)
            
        assert x.dim() == 5, "Input tensor must be 5d"

        return F.max_pool3d(
            x.float(),
            kernel_size=self.kernel_size,
            stride=self.stride,
            padding=self.padding,
            ceil_mode=self.ceil_mode,
        )

    def _torch_or_pool(self, x):
        kd, kh, kw = _to_tuple(self.kernel_size, 3)
        sd, sh, sw = _to_tuple(self.stride, 3)
        pd, ph, pw = _to_tuple(self.padding, 3)

        x = F.pad(x, (pw, pw, ph, ph, pd, pd), value=False)
        x = x.unfold(2, kd, sd).unfold(3, kh, sh).unfold(4, kw, sw).flatten(-3)  # (n, c, out_d, out_h, out_w, kd*kh*kw)

        result = x[..., 0]
        for i in range(1, x.shape[-1]):
            result = result | x[..., i]
        return result

    def set_export_mode(self, export_mode: bool = True):
        """Set export mode for the layer."""
        self.eval()
        self.export_mode = export_mode
