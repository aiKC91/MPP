"""FFT/tridiagonal inverse for a scalar discrete Helmholtz operator."""

import jax
import jax.numpy as jnp


def solve_helmholtz_component(
    rhs: jax.Array,
    dt: float,
    nu: float,
    dx: tuple[float, float, float],
    *,
    periodic_y: bool = False,
    dirichlet_walls_y: bool = False,
) -> jax.Array:
    """Solve ``(I / dt + nu * L) u = rhs`` for the discrete ``L = -Delta``.

    The x/z directions are diagonalized with a real 2-D FFT. Periodic y is
    diagonalized by its discrete Fourier eigenvalues; bounded y is solved as
    independent batched tridiagonal systems. ``dirichlet_walls_y`` selects
    odd-reflection wall values and the corresponding increased endpoint
    diagonal. This is a component Helmholtz inverse, not a full saddle-point
    or Oseen preconditioner.
    """
    if rhs.ndim != 3:
        raise ValueError("rhs must have shape (nx, ny, nz)")
    if dt <= 0.0 or nu < 0.0:
        raise ValueError("dt must be positive and nu must be non-negative")

    nx, ny, nz = rhs.shape
    hx, hy, hz = dx
    nz_r = nz // 2 + 1
    kx = 2.0 * jnp.pi * jnp.fft.fftfreq(nx, d=hx)
    kz = 2.0 * jnp.pi * jnp.fft.rfftfreq(nz, d=hz)
    lam_x = 2.0 * (1.0 - jnp.cos(kx * hx)) / hx**2
    lam_z = 2.0 * (1.0 - jnp.cos(kz * hz)) / hz**2
    lam_xz = lam_x[:, None] + lam_z[None, :]
    rhs_hat = jnp.fft.rfft2(rhs, axes=(0, 2))

    if periodic_y:
        ky = 2.0 * jnp.pi * jnp.fft.fftfreq(ny, d=hy)
        lam_y = 2.0 * (1.0 - jnp.cos(ky * hy)) / hy**2
        denom = 1.0 / dt + nu * (lam_xz[:, None, :] + lam_y[None, :, None])
        return jnp.fft.irfft2(rhs_hat / denom, s=(nx, nz), axes=(0, 2))

    batch = nx * nz_r
    lam_flat = lam_xz.reshape(batch, 1)
    dtype = rhs_hat.dtype
    diag = jnp.broadcast_to(
        1.0 / dt + nu * lam_flat + 2.0 * nu / hy**2,
        (batch, ny),
    ).astype(dtype)
    if dirichlet_walls_y:
        diag = diag.at[:, 0].add(nu / hy**2)
        diag = diag.at[:, -1].add(nu / hy**2)

    off_value = jnp.asarray(-nu / hy**2, dtype=dtype)
    lower = jnp.full((batch, ny), off_value, dtype=dtype).at[:, 0].set(0.0)
    upper = jnp.full((batch, ny), off_value, dtype=dtype).at[:, -1].set(0.0)
    rhs_batch = jnp.moveaxis(rhs_hat, 1, -1).reshape(batch, ny, 1)
    solution = jax.lax.linalg.tridiagonal_solve(lower, diag, upper, rhs_batch)
    solution_hat = jnp.moveaxis(solution.reshape(nx, nz_r, ny), -1, 1)
    return jnp.fft.irfft2(solution_hat, s=(nx, nz), axes=(0, 2))
