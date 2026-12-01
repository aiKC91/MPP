"""Small direct check of the discrete Helmholtz inverse."""

import jax.numpy as jnp

from paper1_core.operators import negative_laplacian
from paper1_core.preconditioner import solve_helmholtz_component


def main() -> None:
    shape = (8, 7, 8)
    spacing = (0.4, 0.3, 0.4)
    rhs = jnp.ones(shape)
    dt, nu = 0.02, 0.01
    solution = solve_helmholtz_component(rhs, dt, nu, spacing)
    residual = solution / dt + nu * negative_laplacian(solution, spacing) - rhs
    print(f"bounded-y Helmholtz residual inf-norm: {jnp.max(jnp.abs(residual)):.3e}")
