"""
The ADAG model: a linear-attention network that maps the observations of one domain,
X in R^{d x n}, to the weighted adjacency matrix A in R^{d x d} of its linear SEM
X = A^T X + E  (paper, Section 3, Eqs. 2-5).

Tokens are variables: the i-th token is the length-n vector of observations of X_i.

    H_0      = LayerNorm(X)                                   [d, n]
    H_l      = LayerNorm(sum_r Q_l^r (K_l^r)^T H_{l-1} / sqrt(k)) + H_{l-1},  l = 1..L-1
    A        = sum_r Q_L^r (K_L^r)^T / sqrt(k)   with the diagonal masked to zero
    X_hat    = A X                                            (reconstruction, Eq. 6)

where Q_l^r = H_{l-1} W_l^{Q,r}, K_l^r = H_{l-1} W_l^{K,r} and W^{Q,r}, W^{K,r} in R^{n x k}.
Every attention layer is linear in H (no softmax), which is what lets the layer-wise update
be read as a fixed-point iteration for the DAG (paper, Section 4).

The model returns ``(X_hat, A)``; ``A[b, i, j]`` is the estimated weight of the edge
j -> i in the row-convention of ``X_hat = A X``.  All training and evaluation code in
this repository compares ``A.transpose(1, 2)`` with the ground-truth matrix W, where
``W[i, j] != 0`` means i -> j (the NOTEARS / DAGMA convention X = X W + Z).
"""
import math

import torch
import torch.nn as nn


class ADAG(nn.Module):
    """Linear-attention DAG estimator.

    Args:
        n_heads:   number of attention heads r (the paper uses 1).
        dk:        key/query width k (the paper uses 20).
        n_layers:  number of attention layers L.
        d:         number of variables (tokens).
        n:         samples per domain, i.e. the token (feature) length. A trained model
                   is tied to this n; see the README for using a model at a different n.
        shrink:    apply a learned entry-wise shrinkage to the attention matrices (``_shrink``).
        n_aux:     number of auxiliary tokens with all-zero input appended to the d variables.

    Input:  x of shape [batch, d, n].
    Output: (x_hat [batch, d, n], A [batch, d, d]).

    Parameters: ``fcq`` / ``fck`` (query / key maps per layer and head), ``fcn`` (layer
    norms) and ``fcpx`` (a per-head d x d output projection that is registered for
    checkpoint compatibility but not applied in ``forward``).
    """

    def __init__(self, n_heads, dk, n_layers, d, n, shrink=False, n_aux=0):
        super().__init__()
        self.n_heads = int(n_heads)
        self.dk = int(dk)
        self.n_layers = int(n_layers)
        self.d = int(d)
        self.n = int(n)
        self.shrink = bool(shrink)
        self.n_aux = int(n_aux)
        self.scale = 1.0 / (self.dk ** 0.5)
        t = self.d + self.n_aux                                      # tokens

        # query / key maps W^{Q,r}_l, W^{K,r}_l : R^n -> R^k, one per layer and head
        self.fcq = nn.ModuleList([nn.ModuleList([nn.Linear(self.n, self.dk) for _ in range(self.n_heads)])
                                  for _ in range(self.n_layers)])
        self.fck = nn.ModuleList([nn.ModuleList([nn.Linear(self.n, self.dk) for _ in range(self.n_heads)])
                                  for _ in range(self.n_layers)])
        # layer normalisation over the whole [d, n] token block, one per layer
        self.fcn = nn.ModuleList([nn.LayerNorm([t, self.n]) for _ in range(self.n_layers)])
        # per-head output projection; registered for checkpoint compatibility, not applied
        self.fcpx = nn.ModuleList([nn.Linear(t, t, bias=False) for _ in range(self.n_heads)])
        if self.shrink:
            self.shrink_p = nn.Parameter(torch.zeros(self.n_layers))
            self.shrink_logtau = nn.Parameter(torch.full((self.n_layers,), math.log(0.5)))
        if self.n_aux:
            self.register_buffer("aux", torch.tensor(self.n_aux))

        # zero diagonal: a variable is never its own parent
        self.register_buffer("mask", torch.ones(t, t) - torch.eye(t), persistent=False)

    def _shrink(self, A, l):
        """A * (1 - a * exp(-(A / (tau * rms(A)))^2)), a = tanh(p_l), tau = exp(logtau_l): entries
        that are small next to the matrix's own root-mean-square move towards zero, large
        entries are unchanged. With p_l = 0 this is the identity."""
        p = self.shrink_p[l]
        rms = (A.pow(2).mean((1, 2), keepdim=True) + 1e-24).sqrt()
        u = A / (rms * self.shrink_logtau[l].exp())
        return A * (2 * torch.sigmoid(-2 * p) - torch.tanh(p) * torch.expm1(-u * u))

    def forward(self, x):
        if x.dim() != 3 or x.shape[1] != self.d or x.shape[2] != self.n:
            raise ValueError(f"expected input [batch, d={self.d}, n={self.n}], got {tuple(x.shape)}")
        x_in = x
        if self.n_aux:
            x = torch.cat([x, x.new_zeros(x.shape[0], self.n_aux, self.n)], 1)
        h = self.fcn[0](x)                                           # [B, d, n]

        # intermediate linear-attention layers with residual connection
        for l in range(self.n_layers - 1):
            if self.shrink:
                Al = 0
                for r in range(self.n_heads):
                    Al = Al + torch.matmul(self.fcq[l][r](h), self.fck[l][r](h).transpose(1, 2)) * self.scale
                upd = torch.matmul(self._shrink(Al, l), h)
            else:
                upd = torch.zeros_like(h)
                for r in range(self.n_heads):
                    q = self.fcq[l][r](h)                            # [B, d, k]
                    k = self.fck[l][r](h)                            # [B, d, k]
                    kv = torch.matmul(k.transpose(1, 2), h) * self.scale  # [B, k, n]
                    upd = upd + torch.matmul(q, kv)                  # [B, d, n]
            h = self.fcn[l + 1](upd) + h

        # output layer: the attention matrix itself is the weighted adjacency estimate
        A = 0
        for r in range(self.n_heads):
            q = self.fcq[-1][r](h)
            k = self.fck[-1][r](h)
            A = A + torch.matmul(q, k.transpose(1, 2)) * self.scale
        A = A * self.mask
        if self.shrink:
            A = self._shrink(A, self.n_layers - 1)
        if self.n_aux:
            A = A[:, :self.d, :self.d]
        x_hat = torch.matmul(A, x_in)                                # [B, d, n]
        return x_hat, A

    def estimate(self, x):
        """Weighted adjacency in the W convention (W[i, j] != 0  <=>  i -> j). [B, d, d]"""
        return self.forward(x)[1].transpose(1, 2)

    @classmethod
    def from_checkpoint(cls, path, n_heads=None, dk=None, n_layers=None, d=None, n=None, device="cpu"):
        """Build the model a checkpoint was saved from and load its weights.

        Every size and option is read from the file; sizes passed explicitly are checked against it.
        """
        state = torch.load(path, map_location="cpu")
        if isinstance(state, dict) and "state_dict" in state:
            state = state["state_dict"]
        n_aux = int(state["aux"]) if "aux" in state else 0
        found = dict(n_heads=sum(1 for key in state if key.startswith("fcq.0.") and key.endswith(".weight")),
                     dk=state["fcq.0.0.weight"].shape[0],
                     n_layers=sum(1 for key in state if key.startswith("fcn.") and key.endswith(".weight")),
                     d=state["fcn.0.weight"].shape[0] - n_aux,
                     n=state["fcq.0.0.weight"].shape[1])
        for name, asked in (("n_heads", n_heads), ("dk", dk), ("n_layers", n_layers), ("d", d), ("n", n)):
            if asked is not None and int(asked) != found[name]:
                raise ValueError(f"{path}: the checkpoint has {name} = {found[name]}, not {asked}")
        model = cls(shrink="shrink_p" in state, n_aux=n_aux, **found)
        model.load_state_dict(state)
        return model.to(device)


def load_model(path, device="cpu"):
    """The model stored in a checkpoint, in eval mode; every size is read from the file."""
    return ADAG.from_checkpoint(path, device=device).eval()
