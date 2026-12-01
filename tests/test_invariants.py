"""Numerical invariant and direct inverse tests."""

import jax
import jax.numpy as jnp
import pytest

from paper1_core.operators import apply_divergence, apply_gradient, negative_laplacian
from paper1_core.preconditioner import solve_helmholtz_component


@pytest.mark.parametrize("periodic_y", [False, True])
def test_mac_gradient_is_negative_adjoint_of_divergence(periodic_y: bool) -> None:
    nx, ny, nz = 6, 7, 8
    key_p, key_x, key_y, key_z = jax.random.split(jax.random.PRNGKey(7), 4)
    uy_ny = ny if periodic_y else ny - 1
    pressure = jax.random.normal(key_p, (nx, ny, nz))
    ux = jax.random.normal(key_x, (nx, ny, nz))
    uy = jax.random.normal(key_y, (nx, uy_ny, nz))
    uz = jax.random.normal(key_z, (nx, ny, nz))
    spacing = (0.2, 0.15, 0.18)
    gx, gy, gz = apply_gradient(pressure, spacing, periodic_y)
    div_u = apply_divergence(ux, uy, uz, spacing, periodic_y)
    lhs = jnp.sum(gx * ux) + jnp.sum(gy * uy) + jnp.sum(gz * uz)
    rhs = -jnp.sum(pressure * div_u)
    assert jnp.allclose(lhs, rhs, atol=2e-5)


@pytest.mark.parametrize("periodic_y", [False, True])
@pytest.mark.parametrize("dirichlet_walls_y", [False, True])
def test_helmholtz_inverse_recovers_rhs(
    periodic_y: bool, dirichlet_walls_y: bool
) -> None:
    shape = (6, 5, 8)
    spacing = (0.31, 0.27, 0.23)
    dt, nu = 0.04, 0.17
    rhs = jax.random.normal(jax.random.PRNGKey(31), shape)
    solution = solve_helmholtz_component(
        rhs,
        dt,
        nu,
        spacing,
        periodic_y=periodic_y,
        dirichlet_walls_y=dirichlet_walls_y,
    )
    recovered = solution / dt + nu * negative_laplacian(
        solution,
        spacing,
        periodic_y=periodic_y,
        dirichlet_walls_y=dirichlet_walls_y,
    )
    assert jnp.allclose(recovered, rhs, atol=1e-5, rtol=1e-5)
