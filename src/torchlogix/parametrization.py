"""LUT parametrization strategies for logic neural networks.
This module provides different ways to parametrize Look-Up Tables (LUTs)
in logic neural networks, using either raw truth table logits,
Walsh-Hadamard basis coefficients, or the indicator-polynomial ('light') basis.
"""

from abc import ABC, abstractmethod
import math
import torch
import torch.nn.functional as F

from .functional import (
    compute_all_logic_ops_vectorized,
    walsh_basis_hard,
    walsh_hadamard_transform,
    light_basis_hard,
    weighted_raw_basis_sum,
    weighted_walsh_basis_sum,
    weighted_light_basis_sum,
    softmax,
    sigmoid,
    sin01,
    gumbel_sigmoid,
)


def setup_parametrization(parametrization: str, lut_rank: int, **parametrization_kwargs):
    param_dict = {
        "raw": RawLUTParametrization,
        "warp": WarpLUTParametrization,
        "light": LightLUTParametrization,
        "fixed-op": FixedOpLUTParametrization,
    }
    if parametrization not in param_dict:
        raise ValueError(
            f"Unsupported parametrization: {parametrization}. "
            f"Choose from {list(param_dict.keys())}."
        )
    param_cls = param_dict[parametrization]
    return param_cls(lut_rank, **parametrization_kwargs)


def _residual_frac_mask(num_neurons: int, frac: float, device) -> torch.Tensor:
    """Boolean mask, True where a gate should start as the pass-through wire.

    Drawn per gate rather than taking a fixed prefix so the wire/non-wire split is
    not correlated with anything downstream (channel index, tree position).
    """
    return torch.rand(num_neurons, device=device) < frac


class LUTParametrization(torch.nn.Module, ABC):
    """Base class for LUT parametrization strategies.

    A parametrization defines how to represent Boolean functions (LUTs)
    as learnable parameters, how to initialize them, and how to compute
    outputs from inputs.
    """

    def __init__(
        self,
        lut_rank: int,
        forward_sampling: str = "soft",
        temperature: float = 1.0,
        weight_init: str = "residual",
        residual_probability: float = 0.951,
        materialize_basis: bool = False,
        residual_frac: float = 0.95,
        residual_logit: float = 4.0,
        residual_offset: float = 3.0,
        entry_activation: str = "sigmoid",
    ):
        """Initialize parametrization.

        Args:
            lut_rank: Number of inputs per logic gate (arity of the LUT).
            forward_sampling: Sampling strategy during forward pass. One of:
                - "soft": Continuous relaxation via softmax/sigmoid
                - "hard": Straight-through hard selection
                - "gumbel_soft": Gumbel-Softmax/Sigmoid continuous relaxation
                - "gumbel_hard": Gumbel-Softmax/Sigmoid straight-through
            temperature: Temperature parameter for sampling operations.
            weight_init: Initialization strategy for weights ("residual" or "random").
            residual_probability: Probability controlling residual initialization.
            materialize_basis: Whether to materialize the 2^lut_rank-dimensional basis
                and calculate the sum via the scalar product with weights (strongly discouraged).
                If False, the weighted sum is calculated in-place, saving memory.
            residual_frac: Share of gates that start as the wire (weight_init="residual-frac").
            residual_logit: |logit| of every entry (weight_init="residual-frac").
            residual_offset: Mean |logit| of the wire entries (weight_init="residual", light
                parametrization only): the lower half of a table starts at -offset, the upper
                half at +offset, before the N(0, 1) noise.
            entry_activation: Truth-table entry activation ("sigmoid" or "sin01", light
                parametrization only).
        """
        super().__init__()
        self.lut_rank = lut_rank
        self.lut_entries = 1 << lut_rank

        # Validate and store sampling configuration
        valid_modes = ["soft", "hard", "gumbel_soft", "gumbel_hard"]
        if forward_sampling not in valid_modes:
            raise ValueError(
                f"forward_sampling must be one of {valid_modes}, got {forward_sampling}"
            )
        if entry_activation not in ("sigmoid", "sin01"):
            raise ValueError(
                f"entry_activation must be 'sigmoid' or 'sin01', got {entry_activation!r}"
            )
        self.forward_sampling = forward_sampling
        self.entry_activation = entry_activation
        # For weight_init="residual-frac": the share of gates that start as the
        # pass-through wire, and the |logit| every gate is written at. Both wires
        # and non-wires get the SAME magnitude, so no entry starts undecided.
        self.residual_frac = float(residual_frac)
        self.residual_logit = float(residual_logit)
        self.residual_offset = float(residual_offset)
        self.temperature = temperature
        self.weight_init = weight_init
        self.residual_probability = residual_probability
        self.materialize_basis = materialize_basis

    @abstractmethod
    def init_weights(
        self,
        num_neurons: int,
        device: str
    ) -> torch.Tensor:
        """Initialize weights for this parametrization.

        Args:
            num_neurons: Number of neurons/kernels.
            weight_init: Initialization strategy ("residual" or "random").
            residual_probability: Probability controlling residual initialization.
            device: Device to allocate weights on.

        Returns:
            Initialized weight tensor.
        """
        pass

    @abstractmethod
    def forward(
        self,
        x: torch.Tensor,
        weight: torch.Tensor,
        training: bool,
        contraction: str
    ) -> torch.Tensor:
        """Compute forward pass (layer-agnostic).

        Args:
            x: Extracted inputs with lut_rank at dimension 1, shape (batch, lut_rank, ...)
            weight: Weight parameters
            training: Whether in training mode
            contraction: Einsum pattern specifying how to combine basis/ops with weights
                        (e.g., 'bnk,nk->bn' for dense, 'bcsfk,fck->bcsf' for conv)

        Returns:
            Output tensor with lut_rank dimension reduced
        """
        pass

    @abstractmethod
    def get_luts(self, weight: torch.Tensor) -> torch.Tensor:
        """Extract LUT truth tables from weights.

        Args:
            weight: Weight parameters.

        Returns:
                - luts: Boolean tensor of truth tables
        """
        pass

    @abstractmethod
    def get_luts_and_ids(self, weight: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Extract LUT truth tables and IDs from weights.

        Args:
            weight: Weight parameters.

        Returns:
            Tuple of (luts, ids) where:
                - luts: Boolean tensor of truth tables
                - ids: Integer tensor of LUT IDs (or None if not applicable)
        """
        pass

    def update_temperature(self, temperature: float):
        self.temperature = temperature
    

class RawLUTParametrization(LUTParametrization):
    """Raw LUT parametrization using direct truth table logits.

    This parametrization directly assigns logits to each possible truth table
    entry, then samples via softmax. Each LUT of rank n has 2^(2^n) possible
    Boolean functions.
    """

    def __init__(
        self,
        lut_rank: int,
        forward_sampling: str = "soft",
        temperature: float = 1.0,
        weight_init: str = "residual",
        residual_probability: float = 0.951,
        materialize_basis: bool = False,
        **kwargs,
    ):
        # NOTE: **kwargs is forwarded. Without it every base-class option added
        # later is silently dropped for these subclasses -- the same failure mode
        # LearnableBinarization had.
        super().__init__(
            lut_rank,
            forward_sampling,
            temperature,
            weight_init,
            residual_probability,
            materialize_basis,
            **kwargs,
        )
        if self.residual_offset != 3.0:
            raise ValueError(f"residual_offset is read by the light parametrization only, got "
                             f"{self.residual_offset} for {type(self).__name__}")
        if self.entry_activation != "sigmoid":
            raise ValueError(f"entry_activation is read by the light parametrization only, got "
                             f"{self.entry_activation!r} for {type(self).__name__}")
        if lut_rank != 2:
            raise ValueError("Raw parametrization currently only supports lut_rank=2")
        # Number of possible Boolean functions (not just truth table entries)
        self.num_functions = 1 << self.lut_entries
        self._tables = {}      # device -> (16, 4) function truth tables

    @torch.compiler.disable
    def init_weights(
        self,
        num_neurons: int,
        device: str
    ) -> torch.Tensor:
        lut_entries = 1 << self.lut_rank
        if self.weight_init == "residual":
            # all weights to 0 except for weight number (1 << (1 << (self.lut_rank - 1))) - 1, 
            # which is set to
            value = math.log((2**lut_entries - 1) * self.residual_probability 
                             - 2**(lut_entries - 1) + 1) - math.log(1 - self.residual_probability)
            weights = torch.zeros((num_neurons, 1 << lut_entries), device=device)
            weights[:, (1 << (1 << (self.lut_rank - 1))) - 1] = value * self.temperature
            return weights
        elif self.weight_init == "residual-frac":
            # Same lever as the light branch: `residual_frac` of gates are the
            # pass-through wire, the rest a DEFINITE other gate drawn uniformly from
            # the remaining truth tables, all at the same |logit| so nothing starts
            # undecided. Here the parameters are gate LOGITS rather than per-address
            # coefficients, so "pick a table" is "pick an index".
            n_tables = 1 << lut_entries
            wire_idx = (1 << (1 << (self.lut_rank - 1))) - 1        # pass-through of A
            lam = self.residual_logit * self.temperature
            pick = torch.randint(0, n_tables - 1, (num_neurons,), device=device)
            pick = pick + (pick >= wire_idx).long()                 # uniform over the OTHERS
            keep = _residual_frac_mask(num_neurons, self.residual_frac, device)
            pick[keep] = wire_idx
            weights = torch.full((num_neurons, n_tables), -lam, device=device)
            weights.scatter_(1, pick.unsqueeze(1), lam)
            return weights
        elif self.weight_init == "random":
            return torch.randn(num_neurons, 1 << lut_entries, device=device)
        raise ValueError(f"Unknown weight_init: {self.weight_init}")


    def forward(
        self,
        x: torch.Tensor,
        weight: torch.Tensor,
        training: bool,
        contraction: str
    ) -> torch.Tensor:
        """Layer-agnostic forward pass.

        Args:
            x: Extracted inputs, shape (batch, lut_rank, ...)
            weight: Weight parameters
            training: Whether in training mode
            contraction: Einsum pattern for combining ops with weights

        Returns:
            Output with lut_rank dimension reduced
        """
        # Extract inputs
        a, b = x[:, 0], x[:, 1]

        if x.dtype != weight.dtype:
            x = x.to(weight.dtype)

        # Sample weights (merged from SoftmaxSampler)
        if training:
            w = self._sample_train(weight)
        else:
            w = self._sample_eval(weight)

        # Handle 1D weight case (single neuron) for backward compatibility
        if w.ndim == 1:
            w = w.unsqueeze(0)

        if self.materialize_basis:
            # add 'k' dimension for basis entries (e.g. 'n,bn->bn' becomes 'nk,bnk->bn')
            contraction_with_basis_dim = contraction.replace(',', 'k,').replace('->', 'k->')
            ops = compute_all_logic_ops_vectorized(a, b)  # Shape: (..., 16)
            return torch.einsum(contraction_with_basis_dim, w, ops)

        return weighted_raw_basis_sum(a, b, w, contraction)
    

    def _sample_train(self, weights: torch.Tensor) -> torch.Tensor:
        """Apply softmax/gumbel_softmax based on forward_sampling mode."""
        if self.forward_sampling == "soft":
            return softmax(weights, tau=self.temperature, hard=False)
        elif self.forward_sampling == "hard":
            return softmax(weights, tau=self.temperature, hard=True)
        elif self.forward_sampling == "gumbel_soft":
            return F.gumbel_softmax(weights, tau=self.temperature, hard=False, dim=-1)
        elif self.forward_sampling == "gumbel_hard":
            return F.gumbel_softmax(weights, tau=self.temperature, hard=True, dim=-1)

    def _sample_eval(self, weights: torch.Tensor) -> torch.Tensor:
        """Select most probable LUT via argmax + one-hot."""
        return F.one_hot(
            weights.argmax(-1), self.num_functions
        ).to(torch.float32)

    def get_luts(self, weight: torch.Tensor) -> torch.Tensor:
        ids = weight.argmax(axis=1)
        luts = ((ids.unsqueeze(-1) >> torch.arange(self.lut_entries, device=ids.device)) & 1).flip(1)
        return luts

    def get_luts_and_ids(self, weight: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        ids = weight.argmax(axis=1)
        luts = ((ids.unsqueeze(-1) >> torch.arange(self.lut_entries, device=ids.device)) & 1).flip(1)
        return luts, ids

    def _function_tables(self, device) -> torch.Tensor:
        """The 16 Boolean functions' truth tables, shape (16, 4), in the table-entry
        (address = 2 * A + B) order of `get_luts`."""
        key = str(device)
        if key not in self._tables:
            ids = torch.arange(self.num_functions, device=device)
            shifts = torch.arange(self.lut_entries, device=device)
            self._tables[key] = ((ids.unsqueeze(-1) >> shifts) & 1).flip(-1).to(torch.float32)
        return self._tables[key]

    def table_entries(self, weights: torch.Tensor, training: bool) -> torch.Tensor:
        """The four table entries per LUT that the fused, lookup and packed kernels consume.

        Training: the probability-weighted mixture of the 16 functions' tables, entry
        c_ij = sum_g softmax(z)_g * g(i, j) (the multilinear extension of the mixture, so
        the kernel's output equals the reference raw forward). Eval: the argmax function's table.

        weights: (..., 16) gate logits
        training: train-mode (soft) or eval-mode (hard) entries
        """
        tables = self._function_tables(weights.device)
        if training:
            return self._sample_train(weights) @ tables
        return tables[weights.argmax(-1)]

    def table_entries_levels(self, weights: list[torch.Tensor], training: bool) -> list[torch.Tensor]:
        """`table_entries` of several (..., 16) logit tensors in one softmax and one matrix product.

        weights: logit tensors (the tree levels of a conv layer)
        training: train-mode (soft) or eval-mode (hard) entries
        """
        if len(weights) == 1:
            return [self.table_entries(weights[0], training)]
        entries = self.table_entries(torch.cat([w.reshape(-1, self.num_functions) for w in weights]), training)
        out, start = [], 0
        for w in weights:
            n = w.numel() // self.num_functions
            out.append(entries[start:start + n].reshape(*w.shape[:-1], self.lut_entries))
            start += n
        return out

    def hard_table(self, weights: torch.Tensor) -> torch.Tensor:
        """Boolean (..., 4) truth table of the most probable function (ties: lowest index)."""
        return self._function_tables(weights.device)[weights.argmax(-1)] > 0


class WarpLUTParametrization(LUTParametrization):
    """Walsh-Hadamard parametrization using basis coefficients.

    This parametrization represents Boolean functions via Walsh-Hadamard
    basis coefficients, which provides a smoother optimization landscape
    and exploits structure in Boolean functions (parity, correlations).
    """

    def __init__(
        self,
        lut_rank: int,
        forward_sampling: str = "soft",
        temperature: float = 1.0,
        weight_init: str = "residual",
        residual_probability: float = 0.951,
        materialize_basis: bool = False,
        **kwargs,
    ):
        # NOTE: **kwargs is forwarded. Without it every base-class option added
        # later is silently dropped for these subclasses -- the same failure mode
        # LearnableBinarization had.
        super().__init__(
            lut_rank,
            forward_sampling,
            temperature,
            weight_init,
            residual_probability,
            materialize_basis,
            **kwargs,
        )
        if self.residual_offset != 3.0:
            raise ValueError(f"residual_offset is read by the light parametrization only, got "
                             f"{self.residual_offset} for {type(self).__name__}")
        if self.entry_activation != "sigmoid":
            raise ValueError(f"entry_activation is read by the light parametrization only, got "
                             f"{self.entry_activation!r} for {type(self).__name__}")
        if lut_rank not in [1, 2, 4, 6]:
            raise ValueError(
                f"Hard-coded Walsh basis only supports lut_rank in [1, 2, 4, 6], got {lut_rank}"
            )

    @torch.compiler.disable
    def init_weights(
        self,
        num_neurons: int,
        device: str,
    ) -> torch.Tensor:
        lut_entries = 1 << self.lut_rank
        if self.weight_init == "residual":
            weights = torch.empty((num_neurons, lut_entries), device=device)
            # identity representation, corresponds to Boolean function, which maps MSB (last single variable) to itself
            identity = 1 - 2 * torch.cat([torch.zeros(lut_entries // 2), torch.ones(lut_entries - lut_entries // 2)]).to(dtype=torch.int32, device=device)
            transformed_identity = (1 / lut_entries) * walsh_hadamard_transform(identity, self.lut_rank, dtype=torch.int32, device=device)
            # transformation for comparibility with raw parametrization
            c_walsh = self.temperature * (math.log(self.residual_probability) - math.log(1 - self.residual_probability))
            weights[:] = c_walsh * transformed_identity.to(torch.float)
            # add random noise proportional to temperature (breaks the tests but helps optimization by breaking symmetry between neurons)
            # weights += self.temperature * 0.1 * torch.randn(num_neurons, lut_entries, device=device)
            return weights
        elif self.weight_init == "residual-catalog":
            identity_truth_table = 1 - 2 * torch.cat([torch.zeros(lut_entries // 2), torch.ones(lut_entries - lut_entries // 2)]).to(dtype=torch.int32, device=device)
            identity_coefficients = (1 / lut_entries) * walsh_hadamard_transform(identity_truth_table, self.lut_rank, dtype=torch.int32, device=device)
            
            # build weights tensor such that all gates are identity initially
            weights = torch.empty((num_neurons, lut_entries), device=device)
            weights[:] = identity_coefficients

            # set 1 - residual_probability fraction of weights to random different functions
            n_different = round(num_neurons * (1 - self.residual_probability))
            random_truth_tables = torch.randint(0, 2, (n_different, lut_entries), device=device)
            random_truth_tables = 1 - 2 * random_truth_tables.to(dtype=torch.int32)
            random_coefficients = (1 / lut_entries) * walsh_hadamard_transform(random_truth_tables, self.lut_rank, dtype=torch.int32, device=device)

            # randomly pick indices to replace
            indices = torch.randperm(num_neurons, device=device)
            weights[indices[:n_different]] = random_coefficients
            return weights
        elif self.weight_init == "random":
            return torch.randn(num_neurons, lut_entries, device=device)
        else:
            raise ValueError(self.weight_init)

    
    def forward(
        self,
        x: torch.Tensor,
        weight: torch.Tensor,
        training: bool,
        contraction: str
    ) -> torch.Tensor:
        """Layer-agnostic forward pass.

        Args:
            x: Extracted inputs, shape (batch, lut_rank, ...)
            weight: Weight parameters
            training: Whether in training mode
            contraction: Einsum pattern for combining basis with weights

        Returns:
            Output with lut_rank dimension reduced
        """
        # Regular forward pass (training or eval without export)
        if x.dtype != weight.dtype:
            x = x.to(weight.dtype)

        # Convert to [-1, +1]
        x = 1 - 2 * x

        if weight.ndim == 1:
            weight = weight.unsqueeze(0)

        if self.materialize_basis:
            # add 'k' dimension for basis entries (e.g. 'n,bn->bn' becomes 'nk,bnk->bn')
            contraction_with_basis_dim = contraction.replace(',', 'k,').replace('->', 'k->')
            x = walsh_basis_hard(x, self.lut_rank)
            x = torch.einsum(contraction_with_basis_dim, weight, x)

        else:
            x = weighted_walsh_basis_sum(x, weight, contraction, self.lut_rank)

        if training:
            x = self._sample_train(-x)
        else:
            x = self._sample_eval(-x)

        return x


    def _sample_train(self, weights: torch.Tensor) -> torch.Tensor:
        """Apply sigmoid/gumbel_sigmoid based on forward_sampling mode."""
        if self.forward_sampling == "soft":
            return sigmoid(weights, tau=self.temperature, hard=False)
        elif self.forward_sampling == "hard":
            return sigmoid(weights, tau=self.temperature, hard=True)
        elif self.forward_sampling == "gumbel_soft":
            return gumbel_sigmoid(weights, tau=self.temperature, hard=False)
        elif self.forward_sampling == "gumbel_hard":
            return gumbel_sigmoid(weights, tau=self.temperature, hard=True)

    def _sample_eval(self, weights: torch.Tensor) -> torch.Tensor:
        """Threshold at 0 for discrete output."""
        return (weights > 0).to(dtype=torch.float32)

    def get_luts(self, weight: torch.Tensor) -> torch.Tensor:
        luts = walsh_hadamard_transform(weight, self.lut_rank)
        return luts < 0

    def get_luts_and_ids(self, weight: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        assert self.lut_rank <= 4, "LUT IDs only supported for lut_rank <= 4 due to combinatorial explosion."
        luts = self.get_luts(weight)

        ids = 2 ** torch.arange(self.lut_entries - 1, -1, -1, device=luts.device)
        ids = (luts * ids.unsqueeze(0)).sum(dim=1)

        return luts, ids
    

class LightLUTParametrization(LUTParametrization):
    """Light DGN parametrization using basis coefficients.

    This parametrization represents Boolean functions via positive
    basis coefficients, which are mapped to [0,1] with sigmoid.
    """

    def __init__(
        self,
        lut_rank: int,
        forward_sampling: str = "soft",
        temperature: float = 1.0,
        weight_init: str = "residual",
        residual_probability: float = 0.951,
        materialize_basis: bool = False,
        **kwargs,
    ):
        # NOTE: **kwargs is forwarded. Without it every base-class option added
        # later is silently dropped for these subclasses -- the same failure mode
        # LearnableBinarization had.
        super().__init__(
            lut_rank,
            forward_sampling,
            temperature,
            weight_init,
            residual_probability,
            materialize_basis,
            **kwargs,
        )
        if lut_rank not in [2, 4, 6]:
            raise ValueError(
                f"Hard-coded Light basis only supports lut_rank in [2, 4, 6], got {lut_rank}"
            )
        if self.entry_activation == "sin01" and self.forward_sampling in ("gumbel_soft", "gumbel_hard"):
            raise ValueError(
                f"entry_activation='sin01' does not support forward_sampling={self.forward_sampling!r}"
            )

    @torch.compiler.disable
    def init_weights(
        self,
        num_neurons: int,
        device: str
    ) -> torch.Tensor:
        lut_entries = 1 << self.lut_rank
        if self.weight_init == "residual":
            weights = torch.randn(num_neurons, lut_entries, device=device)
            weights[:, :lut_entries // 2] -= self.residual_offset
            weights[:, lut_entries // 2:] += self.residual_offset
            if self.entry_activation == "sin01":
                u = (2.0 * torch.sigmoid(weights) - 1.0).clamp(-1.0 + 1e-7, 1.0 - 1e-7)
                return torch.asin(u) * self.temperature
            return weights
        elif self.weight_init == "residual-frac":
            # `residual_frac` of gates start as the pass-through wire; the rest as a
            # DEFINITE other Boolean function, drawn uniformly from the non-wire
            # truth tables and written at the SAME |logit|. So every entry starts
            # committed -- 0% undecided -- rather than as weak noise around 0.
            #
            # This is NOT the same lever as adding Gaussian noise to a residual
            # init. The reference records that the noise version (|logit| ~0.79
            # against wires at 4.0, ~1.2% undecided) measured NULL, while the
            # committed version moved a matched CIFAR-S pair 0.5834 -> 0.5877.
            #
            # ⚠ Address order is MSB-first: light_basis is
            # [(1-A)(1-B), (1-A)B, A(1-B), AB], so address = 2*A + B and the
            # pass-through of A is the UPPER half of the table.
            if self.entry_activation == "sin01":
                p = torch.sigmoid(torch.tensor(self.residual_logit, dtype=torch.float64)).item()
                lam = math.asin(2.0 * p - 1.0) * self.temperature
            else:
                lam = self.residual_logit
            a = torch.arange(lut_entries, device=device)
            wire = (a >= lut_entries // 2).float()                    # pass-through of A
            tables = (torch.rand(num_neurons, lut_entries, device=device) < 0.5).float()
            # redraw any accidental wire so the non-wire share is uniform over the
            # OTHER tables, exactly as specified
            for _ in range(8):
                dup = (tables == wire).all(dim=-1)
                if not dup.any():
                    break
                tables[dup] = (torch.rand(int(dup.sum()), lut_entries,
                                          device=device) < 0.5).float()
            keep = _residual_frac_mask(num_neurons, self.residual_frac, device)
            tables[keep] = wire
            return (tables * 2.0 - 1.0) * lam                          # {0,1} -> -+lam
        elif self.weight_init == "random":
            if self.entry_activation == "sin01":
                u = (2.0 * torch.rand(num_neurons, lut_entries, device=device) - 1.0).clamp(-1.0 + 1e-7, 1.0 - 1e-7)
                return torch.asin(u) * self.temperature
            return torch.rand(num_neurons, lut_entries, device=device)
        else:
            raise ValueError(self.weight_init)
    

    def forward(
        self,
        x: torch.Tensor,
        weight: torch.Tensor,
        training: bool,
        contraction: str
    ) -> torch.Tensor:
        """Layer-agnostic forward pass.

        Args:
            x: Extracted inputs, shape (batch, lut_rank, ...)
            weight: Weight parameters
            training: Whether in training mode
            contraction: Einsum pattern for combining basis with weights

        Returns:
            Output with lut_rank dimension reduced
        """
        # Handle 1D weight case (single neuron) for backward compatibility
        if weight.ndim == 1:
            weight = weight.unsqueeze(0)

        if training:
            w = self._sample_train(weight)
        else:
            w = self._sample_eval(weight)

        if self.materialize_basis:
            # add 'k' dimension for basis entries (e.g. 'n,bn->bn' becomes 'nk,bnk->bn')
            contraction_with_basis_dim = contraction.replace(',', 'k,').replace('->', 'k->')
            x = light_basis_hard(x, self.lut_rank)
            x = torch.einsum(contraction_with_basis_dim, w, x)
        else:
            x = weighted_light_basis_sum(x, w, contraction, self.lut_rank)
        return x


    def _sample_train(self, weights: torch.Tensor) -> torch.Tensor:
        """Apply sigmoid/gumbel_sigmoid/sin01 based on entry_activation and forward_sampling."""
        if self.entry_activation == "sin01":
            if self.forward_sampling == "soft":
                return sin01(weights, tau=self.temperature, hard=False)
            if self.forward_sampling == "hard":
                return sin01(weights, tau=self.temperature, hard=True)
            raise ValueError(
                f"entry_activation='sin01' does not support forward_sampling={self.forward_sampling!r}"
            )
        if self.forward_sampling == "soft":
            return sigmoid(weights, tau=self.temperature, hard=False)
        elif self.forward_sampling == "hard":
            return sigmoid(weights, tau=self.temperature, hard=True)
        elif self.forward_sampling == "gumbel_soft":
            return gumbel_sigmoid(weights, tau=self.temperature, hard=False)
        elif self.forward_sampling == "gumbel_hard":
            return gumbel_sigmoid(weights, tau=self.temperature, hard=True)

    def _sample_eval(self, weights: torch.Tensor) -> torch.Tensor:
        """Threshold entries according to entry_activation for discrete output."""
        return self.hard_table(weights).to(dtype=torch.float32)

    def table_entries(self, weights: torch.Tensor, training: bool) -> torch.Tensor:
        """The four table entries per LUT that the fused, lookup and packed kernels consume.

        weights: (..., 4) entry logits
        training: sigmoid/sin01 entries (train mode) or thresholded entries (eval mode)
        """
        return self._sample_train(weights) if training else self._sample_eval(weights)

    def table_entries_levels(self, weights: list[torch.Tensor], training: bool) -> list[torch.Tensor]:
        """`table_entries` of several (..., 4) logit tensors.

        weights: logit tensors (the tree levels of a conv layer)
        training: train-mode or eval-mode entries
        """
        return [self.table_entries(w, training) for w in weights]

    def hard_table(self, weights: torch.Tensor) -> torch.Tensor:
        """Boolean (..., 4) truth table of the committed LUT."""
        if self.entry_activation == "sin01":
            return torch.sin(weights / self.temperature) > 0
        return weights > 0

    def freeze_value(self, committed: torch.Tensor) -> torch.Tensor:
        """Return saturated logits matching the committed Boolean entries.

        committed: boolean tensor of committed truth-table entries
        """
        mag = (math.pi / 2.0) * self.temperature if self.entry_activation == "sin01" else 120.0
        pos = torch.tensor(mag, dtype=torch.float32, device=committed.device)
        return torch.where(committed, pos, -pos)

    def get_luts(self, weight: torch.Tensor) -> torch.Tensor:
        return self.hard_table(weight)

    def get_luts_and_ids(self, weight: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        assert self.lut_rank <= 4, "LUT IDs only supported for lut_rank <= 4 due to combinatorial explosion."
        luts = self.get_luts(weight)

        ids = 2 ** torch.arange(self.lut_entries - 1, -1, -1, device=luts.device)
        ids = (luts * ids.unsqueeze(0)).sum(dim=1)

        return luts, ids


class FixedOpLUTParametrization(LUTParametrization):
    """The 16 two-input Boolean functions held fixed: a gate's weight is the integer index of its function.

    There is no trained LUT. The functions are in Petersen et al.'s order (as `RawLUTParametrization`: index 3 is the
    pass-through of the first input a, 5 of b, 1 is AND, 6 XOR, 7 OR); the truth table of function i at address
    2 * a + b is bit (3 - address) of i. The training forward is the exact multilinear relaxation of the function
    (AND = ab, XOR = a + b - 2ab), which is the light basis weighted by the 0 / 1 table; on binary inputs, and in
    eval, it is the Boolean function itself. Selecting between functions is the caller's business (a slot layer
    mixes candidates with its own softmax); this class only evaluates one function per gate.
    """

    def __init__(
        self,
        lut_rank: int,
        forward_sampling: str = "soft",
        temperature: float = 1.0,
        weight_init: str = "one-of-each",
        residual_probability: float = 0.951,
        materialize_basis: bool = False,
        **kwargs,
    ):
        super().__init__(
            lut_rank,
            forward_sampling,
            temperature,
            weight_init,
            residual_probability,
            materialize_basis,
            **kwargs,
        )
        if lut_rank != 2:
            raise ValueError("Fixed-op parametrization currently only supports lut_rank=2")
        if forward_sampling != "soft":
            raise ValueError("Fixed-op parametrization has no sampling: forward_sampling must be 'soft'")
        if self.entry_activation != "sigmoid":
            raise ValueError(f"entry_activation is read by the light parametrization only, got "
                             f"{self.entry_activation!r} for {type(self).__name__}")
        if weight_init != "one-of-each":
            raise ValueError(f"Fixed-op weight_init must be 'one-of-each', got {weight_init!r}")
        self.num_functions = 1 << self.lut_entries
        bits = torch.arange(self.lut_entries - 1, -1, -1)
        self.register_buffer(
            "tables",
            ((torch.arange(self.num_functions)[:, None] >> bits) & 1).to(torch.float32),
            persistent=False,
        )

    @torch.compiler.disable
    def init_weights(
        self,
        num_neurons: int,
        device: str
    ) -> torch.Tensor:
        """Function indices 0, 1, ..., 15, 0, 1, ... over the gates (each function once per 16 gates)."""
        return torch.arange(num_neurons, device=device) % self.num_functions

    def table(self, weight: torch.Tensor) -> torch.Tensor:
        """0 / 1 truth table of each gate's function, shape (*weight.shape, 4).

        Args:
            weight: Integer function index per gate.
        """
        return self.tables.to(weight.device)[weight]

    def forward(
        self,
        x: torch.Tensor,
        weight: torch.Tensor,
        training: bool,
        contraction: str
    ) -> torch.Tensor:
        """Layer-agnostic forward pass: the light basis weighted by the gates' 0 / 1 tables.

        Args:
            x: Extracted inputs, shape (batch, lut_rank, ...)
            weight: Integer function index per gate
            training: Unused (the relaxation and the Boolean function are one formula)
            contraction: Einsum pattern for combining the basis with the tables
        """
        w = self._sample_train(weight)
        if w.ndim == 1:
            w = w.unsqueeze(0)
        return weighted_light_basis_sum(x, w, contraction, self.lut_rank)

    def _sample_train(self, weights: torch.Tensor) -> torch.Tensor:
        """The 0 / 1 tables (what the fused slot-mixture kernel takes as gate values)."""
        return self.table(weights)

    def _sample_eval(self, weights: torch.Tensor) -> torch.Tensor:
        """The 0 / 1 tables."""
        return self.table(weights)

    def logits(self, weight: torch.Tensor, scale: float = 1.0) -> torch.Tensor:
        """Light-parametrization logits (+scale / -scale) whose threshold at 0 is each gate's table.

        Args:
            weight: Integer function index per gate.
            scale: Magnitude of the logits; a light layer's soft forward is then the table to within sigmoid(-scale).
        """
        return (self.table(weight) * 2.0 - 1.0) * scale

    def get_luts(self, weight: torch.Tensor) -> torch.Tensor:
        return self.table(weight).bool()

    def get_luts_and_ids(self, weight: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return self.get_luts(weight), weight
