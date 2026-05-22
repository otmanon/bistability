import torch
from dataclasses import dataclass, field
from typing import Callable, Optional, List
import os

import numpy as np
@dataclass
class OptimizeResult:
    """Result of optimization."""
    losses: List[float] = field(default_factory=list)
    grad_norms: List[float] = field(default_factory=list)
    params_history: List[torch.Tensor] = field(default_factory=list)
    best_iter: int = 0
    best_loss: float = float('inf')
    best_params: Optional[torch.Tensor] = None
    terminated_early: bool = False
    termination_reason: str = ""

    def __post_init__(self):
        if self.losses:
            self.best_iter = int(torch.argmin(torch.tensor(self.losses)).item())
            self.best_loss = self.losses[self.best_iter]
            self.best_params = self.params_history[self.best_iter]


def optimizeAdam(
    objective_fn: Callable[[torch.Tensor], torch.Tensor],
    params_init: torch.Tensor,
    num_iters: int = 1000,
    lr: float = 1e-3,
    line_search: bool = False,
    ls_alpha_init: float = 1.0,
    ls_beta: float = 0.5,
    ls_c: float = 1e-4,
    ls_max_iters: int = 100,
    verbose: bool = True,
    print_every: int = 1,
    checkpoint_path: str = None,
    stall_history: int = 3,
    stall_threshold: float = 1e-8,
    optimizer_type: str = "adam", # one of adam, gradient_descent
) -> OptimizeResult:
    """
    Optimize an objective function using Adam with an optional backtracking line search.

    Args:
        objective_fn: Callable that takes a parameter tensor and returns a scalar loss.
        params_init: Initial parameter tensor.
        num_iters: Number of optimization iterations.
        lr: Learning rate for Adam (used as max step size when line_search=True).
        line_search: If True, apply backtracking line search after computing Adam direction.
        ls_alpha_init: Initial step size for line search.
        ls_beta: Backtracking factor (multiply step size by this each iteration).
        ls_c: Armijo sufficient decrease parameter.
        ls_max_iters: Maximum number of line search backtracks.
        verbose: Print progress.
        print_every: Print every N iterations.
        checkpoint_path: If set, save checkpoint dict to this path every iteration.
        stall_history: Number of consecutive iterations over which to check for
            stalling.  Set to 0 or None to disable stall detection.
        stall_threshold: If the absolute loss change is below this value for
            ``stall_history`` consecutive iterations the optimisation terminates
            early.

    Returns:
        OptimizeResult with losses, gradient norms, parameter history, and best result.
    """
    a = params_init.clone().detach().requires_grad_(True)
    if optimizer_type == "adam":
        optimizer = torch.optim.Adam([a], lr=lr)
    elif optimizer_type == "gradient_descent":
        optimizer = torch.optim.SGD([a], lr=lr)
    else:
        raise ValueError(f"Invalid optimizer type: {optimizer_type}")

    if checkpoint_path is not None:
        os.makedirs(os.path.dirname(checkpoint_path), exist_ok=True)

    # Normalise stall_history so that None / 0 disables the check
    if stall_history is None or stall_history <= 0:
        stall_history = 0

    losses = []
    grad_norms = []
    params_history = []
    terminated_early = False
    termination_reason = ""

    for i in range(num_iters):
        optimizer.zero_grad()
        loss = objective_fn(a)
        loss.backward()

        grad = a.grad.clone()
        grad_norm = grad.norm().item()
        
        losses.append(loss.item())
        grad_norms.append(grad_norm)
        params_history.append(a.clone().detach())
        
        # print(f"params: {a.clone().detach().numpy()}")
        if line_search:
            # Store current params and loss
            loss_val = loss.item()
            params_before = a.data.clone()

            # Compute Adam update direction (take a step, measure direction, revert)
            optimizer.step()
            direction = a.data - params_before
            a.data.copy_(params_before)

            # Backtracking line search along Adam direction
            alpha = ls_alpha_init
            directional_deriv = torch.dot(grad.flatten(), direction.flatten()).item()

            for _ in range(ls_max_iters):
                a.data.copy_(params_before + alpha * direction)
                with torch.no_grad():
                    new_loss = objective_fn(a).item()
                if new_loss <= loss_val + ls_c * alpha * directional_deriv:
                    break
                alpha *= ls_beta

            print(f"LS alpha: {alpha}")
            # a.data is already set to the accepted step
        else:
            optimizer.step()

   

        if verbose and i % print_every == 0:
            print(f"Iteration {i}, Loss: {loss.item():.6e}, |grad|: {grad_norm:.6e}")

        if checkpoint_path is not None:
            ckpt_dict = {
                'losses': losses,
                'grad_norms': grad_norms,
                'params_history': params_history,
            }
            np.save(checkpoint_path, ckpt_dict)

        # ── stall detection ───────────────────────────────────────────────
        if stall_history > 0 and len(losses) > stall_history:
            recent = losses[-(stall_history + 1):]          # last (h+1) entries
            deltas = [abs(recent[k + 1] - recent[k]) for k in range(stall_history)]
            if all(d < stall_threshold for d in deltas):
                terminated_early = True
                termination_reason = (
                    f"Stalled: |delta loss| < {stall_threshold} for "
                    f"{stall_history} consecutive iterations (iter {i})"
                )
                if verbose:
                    print(termination_reason)
                break

    result = OptimizeResult(
        losses=losses,
        grad_norms=grad_norms,
        params_history=params_history,
        terminated_early=terminated_early,
        termination_reason=termination_reason,
    )
    # Set best
    result.best_iter = int(torch.argmin(torch.tensor(losses)).item())
    result.best_loss = losses[result.best_iter]
    result.best_params = params_history[result.best_iter]

    return result