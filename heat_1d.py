#!/usr/bin/env python3
"""
Simple 1D heat equation solver using explicit finite differences.

PDE:    u_t = alpha * u_xx   on x in [0, L], t in [0, T]
BCs:    u(0, t) = 0, u(L, t) = 0  (Dirichlet)
IC:     u(x, 0) = sin(pi * x / L)

Reads parameters from 'config.ini' and writes results to a CSV file.
"""

import configparser
import numpy as np


def read_config(filename: str = "config.ini") -> dict:
    """Read simulation parameters from a configuration file."""
    config = configparser.ConfigParser()
    read_files = config.read(filename)
    if not read_files:
        raise FileNotFoundError(f"Configuration file '{filename}' not found.")
    if "simulation" not in config:
        raise KeyError(f"Section 'simulation' not found in configuration file '{filename}'.")
    p = config["simulation"]
    params = {
        "alpha": float(p.get("alpha", 1.0)),
        "L": float(p.get("L", 1.0)),
        "nx": int(p.get("nx", 51)),        # number of grid points
        "dt": float(p.get("dt", 1e-4)),
        "t_final": float(p.get("t_final", 0.1)),
        "output_file": p.get("output_file", "heat_solution.csv"),
    }
    return params


def solve_heat_equation(alpha, L, nx, dt, t_final):
    """
    Solve u_t = alpha u_xx on [0, L] with zero Dirichlet BC and sine IC.

    Returns:
        x (np.ndarray): spatial grid points, shape (nx,)
        u (np.ndarray): solution array at final time, shape (nx,)
    """
    dx = L / (nx - 1)
    x = np.linspace(0.0, L, nx)

    # Stability condition for explicit scheme:
    r = alpha * dt / dx**2
    if r > 0.5:
        raise ValueError(f"Time step too large for stability: r = {r} > 0.5")

    # Initial condition: u(x, 0) = sin(pi x / L)
    u = np.sin(np.pi * x / L)

    # Apply BCs explicitly (redundant for sine IC but kept for clarity)
    u[0] = 0.0
    u[-1] = 0.0

    n_steps = int(t_final / dt)
    for _ in range(n_steps):
        u_new = u.copy()
        # Explicit finite difference: u_i^{n+1} = u_i^n + r (u_{i+1}^n - 2 u_i^n + u_{i-1}^n)
        u_new[1:-1] = u[1:-1] + r * (u[2:] - 2.0 * u[1:-1] + u[:-2])
        u = u_new

    return x, u


def write_results(filename: str, x: np.ndarray, u: np.ndarray):
    """Write (x, u) pairs to a CSV file."""
    data = np.column_stack((x, u))
    header = "x,u"
    np.savetxt(filename, data, delimiter=",", header=header, comments='')


def example_run():
    """
    Small example / test:

    Uses default parameters from 'config.ini' (or built-in defaults)
    to solve the heat equation and prints a basic check against
    the analytical solution for the chosen IC.
    """
    params = read_config("config.ini")
    x, u_num = solve_heat_equation(
        alpha=params["alpha"],
        L=params["L"],
        nx=params["nx"],
        dt=params["dt"],
        t_final=params["t_final"],
    )
    write_results(params["output_file"], x, u_num)

    # Analytical solution for this IC:
    # u(x, t) = exp(-alpha (pi/L)^2 t) * sin(pi x / L)
    t = params["t_final"]
    alpha = params["alpha"]
    L = params["L"]
    u_exact = np.exp(-alpha * (np.pi / L) ** 2 * t) * np.sin(np.pi * x / L)

    # Simple accuracy check (L2 error)
    error = np.sqrt(np.mean((u_num - u_exact) ** 2))
    print("Example run finished.")
    print(f"L2 error vs. analytical solution at t={t:.3e}: {error:.3e}")
    print(f"Results written to: {params['output_file']}")


if __name__ == "__main__":
    # Example usage:
    # 1. Create a file 'config.ini' in the same folder with e.g.:
    #    [simulation]
    #    alpha = 1.0
    #    L = 1.0
    #    nx = 51
    #    dt = 1e-4
    #    t_final = 0.1
    #    output_file = heat_solution.csv
    #
    # 2. Run: python heat_1d.py
    # 3. Inspect 'heat_solution.csv' (two columns: x, u).
    example_run()