"""Basic MAC-grid operators with periodic x/z and optional periodic y."""

from typing import NamedTuple

import jax
import jax.numpy as jnp


class MACState(NamedTuple):
    """Velocity components on MAC faces and pressure at cell centers."""

    ux: jax.Array
    uy: jax.Array
    uz: jax.Array
    p: jax.Array


def apply_divergence(
    ux: jax.Array,
    uy: jax.Array,
    uz: jax.Array,
    dx: tuple[float, float, float],
    periodic_y: bool = False,
) -> jax.Array:
    """Return cell-centered divergence for a MAC velocity field."""
    hx, hy, hz = dx
    dux = (jnp.roll(ux, -1, axis=0) - ux) / hx
    duz = (jnp.roll(uz, -1, axis=2) - uz) / hz
    if periodic_y:
        duy = (jnp.roll(uy, -1, axis=1) - uy) / hy
    else:
        uy_full = jnp.pad(uy, ((0, 0), (1, 1), (0, 0)))
        duy = (uy_full[:, 1:, :] - uy_full[:, :-1, :]) / hy
    return dux + duy + duz


def apply_gradient(
    pressure: jax.Array,
    dx: tuple[float, float, float],
    periodic_y: bool = False,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Return the face-centered backward pressure gradient."""
    hx, hy, hz = dx
    gx = (pressure - jnp.roll(pressure, 1, axis=0)) / hx
    gz = (pressure - jnp.roll(pressure, 1, axis=2)) / hz
    if periodic_y:
        gy = (pressure - jnp.roll(pressure, 1, axis=1)) / hy
    else:
        gy = (pressure[:, 1:, :] - pressure[:, :-1, :]) / hy
    return gx, gy, gz


def negative_laplacian(
    field: jax.Array,
    dx: tuple[float, float, float],
    *,
    periodic_y: bool = False,
    dirichlet_walls_y: bool = False,
) -> jax.Array:
    """Apply the componentwise negative Laplacian used by the Helmholtz inverse.

    x and z are periodic. In bounded y, a zero ghost value is used unless
    ``dirichlet_walls_y`` is true, in which case odd reflection enforces a
    homogeneous Dirichlet value at the wall halfway between samples.
    """
    hx, hy, hz = dx
    lap_x = (2.0 * field - jnp.roll(field, 1, axis=0) - jnp.roll(field, -1, axis=0)) / hx**2
    lap_z = (2.0 * field - jnp.roll(field, 1, axis=2) - jnp.roll(field, -1, axis=2)) / hz**2
    if periodic_y:
        lap_y = (
            2.0 * field - jnp.roll(field, 1, axis=1) - jnp.roll(field, -1, axis=1)
        ) / hy**2
    else:
        if dirichlet_walls_y:
            y_full = jnp.concatenate((-field[:, :1, :], field, -field[:, -1:, :]), axis=1)
        else:
            y_full = jnp.pad(field, ((0, 0), (1, 1), (0, 0)))
        lap_y = (
            2.0 * field - y_full[:, :-2, :] - y_full[:, 2:, :]
        ) / hy**2
    return lap_x + lap_y + lap_z
