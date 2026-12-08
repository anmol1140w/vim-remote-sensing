import math
from typing import Optional
import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange, repeat

try:
    from mamba_ssm.ops.selective_scan_interface import selective_scan_fn as _cuda_selective_scan_fn
except ImportError:
    _cuda_selective_scan_fn = None

try:
    from causal_conv1d import causal_conv1d_fn as _cuda_causal_conv1d_fn
except ImportError:
    _cuda_causal_conv1d_fn = None


class RMSNorm(nn.Module):
    """Root Mean Square Layer Normalization (pure PyTorch, device-agnostic)."""

    def __init__(self, d_model: int, eps: float = 1e-5) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(d_model))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        input_dtype = x.dtype
        x_fp32 = x.float()
        normed = x_fp32 * torch.rsqrt(x_fp32.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (normed * self.weight.float()).to(input_dtype)


class DropPath(nn.Module):
    """Stochastic Depth per sample."""

    def __init__(self, drop_prob: float = 0.0) -> None:
        super().__init__()
        self.drop_prob = drop_prob

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.drop_prob == 0.0 or not self.training:
            return x
        keep_prob = 1.0 - self.drop_prob
        shape = (x.shape[0],) + (1,) * (x.ndim - 1)
        random_tensor = x.new_empty(shape).bernoulli_(keep_prob)
        if keep_prob > 0.0:
            random_tensor.div_(keep_prob)
        return x * random_tensor


def selective_scan_ref(
    u: torch.Tensor,
    delta: torch.Tensor,
    A: torch.Tensor,
    B: torch.Tensor,
    C: torch.Tensor,
    D: Optional[torch.Tensor] = None,
    z: Optional[torch.Tensor] = None,
    delta_bias: Optional[torch.Tensor] = None,
    delta_softplus: bool = True,
) -> torch.Tensor:
    """
    Pure-PyTorch selective state space scan (matches mamba_ssm reference equations).

    Runs on CPU, Intel XPU, Apple MPS, and CUDA without requiring custom CUDA compilation.
    """
    dtype_in = u.dtype
    u_fp32 = u.float()
    delta_fp32 = delta.float()
    if delta_bias is not None:
        delta_fp32 = delta_fp32 + delta_bias.float().unsqueeze(0).unsqueeze(-1)
    if delta_softplus:
        delta_fp32 = F.softplus(delta_fp32)

    batch_size, d_inner, seq_len = u_fp32.shape
    d_state = A.shape[1]

    B_fp32 = B.float()
    C_fp32 = C.float()

    delta_A = torch.exp(torch.einsum("bdl,dn->bdln", delta_fp32, A.float()))
    delta_B_u = torch.einsum("bdl,bnl,bdl->bdln", delta_fp32, B_fp32, u_fp32)

    state = u_fp32.new_zeros((batch_size, d_inner, d_state))
    ys = []
    for step in range(seq_len):
        state = delta_A[:, :, step] * state + delta_B_u[:, :, step]
        y_step = torch.einsum("bdn,bn->bd", state, C_fp32[:, :, step])
        ys.append(y_step)

    y = torch.stack(ys, dim=2)
    if D is not None:
        y = y + u_fp32 * D.float().unsqueeze(0).unsqueeze(-1)
    if z is not None:
        y = y * F.silu(z.float())
    return y.to(dtype=dtype_in)


class BidirectionalMamba(nn.Module):
    """
    Bidirectional Selective State Space Mixer (Vision Mamba / Vim v2, arXiv:2401.09417).

    Processes token sequences in both forward and backward directions with independent
    depthwise causal convolutions and selective state-space parameters, then averages
    the directional outputs before the output projection. Automatically uses `mamba_ssm`
    CUDA kernels when running on CUDA with `mamba-ssm` installed, and falls back to
    pure-PyTorch selective scan otherwise.
    """

    def __init__(
        self,
        d_model: int,
        d_state: int = 16,
        d_conv: int = 4,
        expand: int = 2,
        dt_min: float = 0.001,
        dt_max: float = 0.1,
        dt_init_floor: float = 1e-4,
        conv_bias: bool = True,
        bias: bool = False,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.d_state = d_state
        self.d_conv = d_conv
        self.expand = expand
        self.d_inner = int(expand * d_model)
        self.dt_rank = math.ceil(d_model / 16)

        self.in_proj = nn.Linear(d_model, self.d_inner * 2, bias=bias)

        # Forward branch
        self.conv1d = nn.Conv1d(
            in_channels=self.d_inner,
            out_channels=self.d_inner,
            bias=conv_bias,
            kernel_size=d_conv,
            groups=self.d_inner,
            padding=d_conv - 1,
        )
        self.x_proj = nn.Linear(self.d_inner, self.dt_rank + d_state * 2, bias=False)
        self.dt_proj = nn.Linear(self.dt_rank, self.d_inner, bias=True)
        self.A_log = nn.Parameter(self._init_A_log(self.d_inner, d_state))
        self.D = nn.Parameter(torch.ones(self.d_inner))

        # Backward branch (Vim v2 independent backward scan parameters)
        self.conv1d_b = nn.Conv1d(
            in_channels=self.d_inner,
            out_channels=self.d_inner,
            bias=conv_bias,
            kernel_size=d_conv,
            groups=self.d_inner,
            padding=d_conv - 1,
        )
        self.x_proj_b = nn.Linear(self.d_inner, self.dt_rank + d_state * 2, bias=False)
        self.dt_proj_b = nn.Linear(self.dt_rank, self.d_inner, bias=True)
        self.A_b_log = nn.Parameter(self._init_A_log(self.d_inner, d_state))
        self.D_b = nn.Parameter(torch.ones(self.d_inner))

        self.out_proj = nn.Linear(self.d_inner, d_model, bias=bias)

        self._init_dt_proj(self.dt_proj, dt_min, dt_max, dt_init_floor)
        self._init_dt_proj(self.dt_proj_b, dt_min, dt_max, dt_init_floor)

    @staticmethod
    def _init_A_log(d_inner: int, d_state: int) -> torch.Tensor:
        A = repeat(
            torch.arange(1, d_state + 1, dtype=torch.float32),
            "n -> d n",
            d=d_inner,
        ).contiguous()
        return torch.log(A)

    def _init_dt_proj(
        self, dt_proj: nn.Linear, dt_min: float, dt_max: float, dt_init_floor: float
    ) -> None:
        dt_init_std = self.dt_rank ** -0.5
        nn.init.uniform_(dt_proj.weight, -dt_init_std, dt_init_std)
        dt = torch.exp(
            torch.rand(self.d_inner) * (math.log(dt_max) - math.log(dt_min))
            + math.log(dt_min)
        ).clamp(min=dt_init_floor)
        inv_dt = dt + torch.log(-torch.expm1(-dt))
        with torch.no_grad():
            dt_proj.bias.copy_(inv_dt)
        dt_proj.bias._no_reinit = True

    def _run_branch(
        self,
        x: torch.Tensor,
        z: torch.Tensor,
        conv1d: nn.Conv1d,
        x_proj: nn.Linear,
        dt_proj: nn.Linear,
        A_log: nn.Parameter,
        D: nn.Parameter,
    ) -> torch.Tensor:
        seq_len = x.shape[-1]

        if x.is_cuda and _cuda_causal_conv1d_fn is not None:
            conv_weight = rearrange(conv1d.weight, "d 1 w -> d w")
            u = _cuda_causal_conv1d_fn(
                x=x.contiguous(),
                weight=conv_weight,
                bias=conv1d.bias,
                activation="silu",
            )
        else:
            u = F.silu(conv1d(x)[..., :seq_len])

        x_dbl = x_proj(rearrange(u, "b d l -> (b l) d"))
        dt, B_mat, C_mat = torch.split(
            x_dbl, [self.dt_rank, self.d_state, self.d_state], dim=-1
        )
        dt = rearrange(dt_proj.weight @ dt.t(), "d (b l) -> b d l", l=seq_len)
        B_mat = rearrange(B_mat, "(b l) n -> b n l", l=seq_len).contiguous()
        C_mat = rearrange(C_mat, "(b l) n -> b n l", l=seq_len).contiguous()
        A = -torch.exp(A_log.float())

        if x.is_cuda and _cuda_selective_scan_fn is not None:
            return _cuda_selective_scan_fn(
                u.contiguous(),
                dt.contiguous(),
                A,
                B_mat,
                C_mat,
                D.float(),
                z=z.contiguous(),
                delta_bias=dt_proj.bias.float(),
                delta_softplus=True,
                return_last_state=False,
            )

        return selective_scan_ref(
            u,
            dt,
            A,
            B_mat,
            C_mat,
            D=D,
            z=z,
            delta_bias=dt_proj.bias,
            delta_softplus=True,
        )

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """
        Args:
            hidden_states: Tensor of shape (B, L, D).
        Returns:
            Tensor of shape (B, L, D).
        """
        xz = rearrange(self.in_proj(hidden_states), "b l d -> b d l")
        x, z = xz.chunk(2, dim=1)

        out_fwd = self._run_branch(
            x, z, self.conv1d, self.x_proj, self.dt_proj, self.A_log, self.D
        )
        out_bwd = self._run_branch(
            x.flip([-1]),
            z.flip([-1]),
            self.conv1d_b,
            self.x_proj_b,
            self.dt_proj_b,
            self.A_b_log,
            self.D_b,
        )

        merged = (out_fwd + out_bwd.flip([-1])) * 0.5
        return self.out_proj(rearrange(merged, "b d l -> b l d"))


class VimBlock(nn.Module):
    """2-way Bidirectional Vision Mamba block with pre-norm residual connection."""

    def __init__(
        self,
        dim: int,
        d_state: int = 16,
        d_conv: int = 4,
        expand: int = 2,
        drop_path: float = 0.0,
        rms_norm: bool = True,
        norm_eps: float = 1e-5,
    ) -> None:
        super().__init__()
        norm_cls = RMSNorm if rms_norm else nn.LayerNorm
        self.norm = norm_cls(dim, eps=norm_eps)
        self.mixer = BidirectionalMamba(
            d_model=dim, d_state=d_state, d_conv=d_conv, expand=expand
        )
        self.drop_path = DropPath(drop_path) if drop_path > 0.0 else nn.Identity()

    def forward(
        self,
        x: torch.Tensor,
        row_2_col_idx: Optional[torch.Tensor] = None,
        col_2_row_idx: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        return x + self.drop_path(self.mixer(self.norm(x)))


class CrossScanVimBlock(nn.Module):
    """
    4-way Spatial Cross-Scan Vision Mamba block (SatMamba-style, arXiv:2502.00435).

    Performs bidirectional selective scans along both row-major and column-major spatial
    orders, then merges both directional representations in row-major order.
    """

    def __init__(
        self,
        dim: int,
        d_state: int = 16,
        d_conv: int = 4,
        expand: int = 2,
        drop_path: float = 0.0,
        rms_norm: bool = True,
        norm_eps: float = 1e-5,
    ) -> None:
        super().__init__()
        norm_cls = RMSNorm if rms_norm else nn.LayerNorm
        self.norm = norm_cls(dim, eps=norm_eps)
        self.row_mixer = BidirectionalMamba(
            d_model=dim, d_state=d_state, d_conv=d_conv, expand=expand
        )
        self.col_mixer = BidirectionalMamba(
            d_model=dim, d_state=d_state, d_conv=d_conv, expand=expand
        )
        self.drop_path = DropPath(drop_path) if drop_path > 0.0 else nn.Identity()

    def forward(
        self,
        x: torch.Tensor,
        row_2_col_idx: Optional[torch.Tensor] = None,
        col_2_row_idx: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        h = self.norm(x)
        row_out = self.row_mixer(h)

        if row_2_col_idx is not None and col_2_row_idx is not None:
            dim = h.shape[-1]
            h_col = torch.gather(
                h, dim=1, index=row_2_col_idx.unsqueeze(-1).expand(-1, -1, dim)
            )
            col_out = self.col_mixer(h_col)
            col_out_in_row = torch.gather(
                col_out, dim=1, index=col_2_row_idx.unsqueeze(-1).expand(-1, -1, dim)
            )
            merged = 0.5 * (row_out + col_out_in_row)
        else:
            merged = row_out

        return x + self.drop_path(merged)
