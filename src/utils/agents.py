"""
Representative Agent class

Note: This code assumes the external processes (`longRunRisk`, `consProcess`) provide the
same minimal methods used previously:
- longRunRisk.getVolatility(), longRunRisk.getAR(), longRunRisk.drawGH(x, points)
- consProcess.getLongRunMean(), consProcess.getVolatility()
- gaussHermiteUnivariate and gaussHermiteMultivariate are imported from common.gaussHermite
"""
from __future__ import annotations
from typing import Optional, Tuple
import numpy as np
from utils.gauss_hermite import gaussHermiteMultivariate, gaussHermiteUnivariate

class RepAgent:
    """Representative agent solver for the (UC) contraction mapping.

    The implementation favors explicit initialization, immutability of solver configuration
    where appropriate, vectorized operations, and defensive error handling.
    """
    def __init__(
        self,
        gamma: float = 10.0,
        psi: float = 1.5,
        beta: float = 0.99,
        ) -> None:
        # economic parameters
        self._gamma = float(gamma)
        self._psi = float(psi)
        self._beta = float(beta)

        # processes (must be set via setup or setters)
        self.cons_process = None
        self.long_run_risk = None

        # grid / solver state
        self.x_grid: Optional[np.ndarray] = None
        self.uc_values: Optional[np.ndarray] = None

        # Gauss-Hermite
        self.gh_points: Optional[np.ndarray] = None
        self.gh_weights: Optional[np.ndarray] = None
        self.gh_mv: Optional[np.ndarray] = None # flattened grid x points array

        # solver options
        self.tolerance = 1e-6
        self.max_iter = 10_000

        # cached derived terms
        self._update_cached_terms()

    # ----------------------------- properties -----------------------------
    @property
    def gamma(self) -> float:
        return self._gamma

    @gamma.setter
    def gamma(self, value: float) -> None:
        self._gamma = float(value)
        self._update_cached_terms()

    @property
    def psi(self) -> float:
        return self._psi

    @psi.setter
    def psi(self, value: float) -> None:
        self._psi = float(value)
        self._update_cached_terms()

    @property
    def beta(self) -> float:
        return self._beta

    @beta.setter
    def beta(self, value: float) -> None:
        self._beta = float(value)
        self._update_cached_terms()

    # ----------------------------- helpers -------------------------------
    def _update_cached_terms(self) -> None:
        """Update derived constants used across computations.


        Called whenever core parameters change.
        """
        self._term_gamma = 1.0 - self._gamma
        # protect against invalid psi (1.0)
        if np.isclose(1.0 - 1.0 / self._psi, 0.0):
            raise ValueError("psi leads to division by zero in term computation")
        self._term_psi = 1.0 / (1.0 - 1.0 / self._psi)

    # ----------------------------- initialization ------------------------
    def setup(
        self,
        cons_process,
        long_run_risk,
        nr_points: int,
        initial_values: np.ndarray,
        gh_deg: int,
        vola_scale: float = 3.5,
        tolerance: float = 1e-6,
        max_iter: int = 10_000,
        ) -> None:
        """Configure and setup the solver and grid parameters


        Parameters
        ----------
        cons_process : object
        Consumption process object exposing getLongRunMean() and getVolatility().
        long_run_risk : object
        Long-run risk process exposing getVolatility(), getAR(), drawGH(x, points).
        nr_points : int
        Number of grid points for x_grid.
        initial_values : np.ndarray
        Initial UC values on the grid (shape: (nr_points,)).
        gh_deg : int
        Degree of Gauss-Hermite; number of quadrature points.
        vola_scale : float
        Scaling factor for the grid width (default 3.5).
        tolerance : float
        Convergence tolerance for the contraction solver.
        max_iter : int
        Maximum iterations for the contraction solver.
        """
        self.cons_process = cons_process
        self.long_run_risk = long_run_risk
        self.tolerance = float(tolerance)
        self.max_iter = int(max_iter)


        self._init_grid(nr_points, vola_scale=vola_scale)
        self._init_interpolant(initial_values)
        self._init_gauss_hermite(gh_deg)

    def _require_processes(self) -> None:
        if self.cons_process is None or self.long_run_risk is None:
            raise RuntimeError("cons_process and long_run_risk must be set before calling this method")


    def _init_grid(self, nr_points: int, vola_scale: float = 3.5) -> None:
        """Create x grid for interpolation. Requires long_run_risk to be set."""
        self._require_processes()
        sigma = float(self.long_run_risk.getVolatility())
        ar = float(self.long_run_risk.getAR())
        if not (0.0 <= abs(ar) < 1.0):
            print(f"AR close to 1: {ar}")
        lsdv = sigma / np.sqrt(1.0 - ar ** 2)
        self.x_grid = np.linspace(-lsdv * vola_scale, lsdv * vola_scale, int(nr_points))


    def _init_interpolant(self, initial_values: np.ndarray) -> None:
        """Store interpolant values. Expects shape (nr_points,)."""
        arr = np.asarray(initial_values, dtype=float)
        if self.x_grid is None or arr.size != self.x_grid.size:
            raise ValueError("initial_values must have the same length as x_grid")
        self.uc_values = arr.copy()

    def _init_gauss_hermite(self, deg: int) -> None:
        """Compute Gauss-Hermite nodes/weights and precompute GH matrix for vectorized contraction.


        The code first attempts to call `drawGH` in a vectorized manner. If the external
        process doesn't support vectorized calls, we gracefully fallback to a loop-based
        construction.
        """
        self._require_processes()
        if self.x_grid is None:
            raise RuntimeError("x_grid must be initialized before calling _init_gauss_hermite")


        gh_points, gh_weights = gaussHermiteUnivariate(deg, self.long_run_risk)
        self.gh_points = np.asarray(gh_points)
        self.gh_weights = np.asarray(gh_weights)


        # Try to obtain a matrix of draws of shape (n_grid, deg) in a vectorized manner.
        try:
            # Many implementations could accept array inputs (x: (n_grid,1), points: (1,deg)).
            # We call drawGH once with broadcasted inputs and expect a (n_grid, deg) output.
            trial = self.long_run_risk.drawGH(self.x_grid[:, None], self.gh_points[None, :])
            gh_mv = np.asarray(trial)
            if gh_mv.shape != (self.x_grid.size, self.gh_points.size):
                raise ValueError("vectorized drawGH returned unexpected shape")
        except Exception:
            # Fallback: iterate over x_grid (still reasonably fast for moderate sizes).
            gh_mv = np.empty((self.x_grid.size, self.gh_points.size), dtype=float)
            for i, x in enumerate(self.x_grid):
                gh_mv[i, :] = np.asarray(self.long_run_risk.drawGH(x, self.gh_points))


        # Flatten to mimic original representation where needed, but keep 2D for clarity.
        self.gh_mv = gh_mv # shape: (n_grid, deg)
        

    # ----------------------------- solver --------------------------------
    def _contraction_step(self) -> np.ndarray:
        """Compute one contraction mapping update on the whole grid and return new UC values.


        Vectorized across grid and GH nodes.
        """
        if self.uc_values is None or self.gh_mv is None or self.gh_weights is None:
            raise RuntimeError("Solver not fully initialized: uc_values, gh_mv and gh_weights required")


        # 1) Clip GH samples to the grid domain for safe interpolation
        x_min, x_max = float(self.x_grid.min()), float(self.x_grid.max())
        gh_mv_clipped = np.clip(self.gh_mv, x_min, x_max)


        # 2) Interpolate uc_values at the GH sample points. Result: (n_grid, deg)
        # Use np.interp which accepts 1-d inputs; flatten/reshape to reuse it vectorized.
        flat_interp = np.interp(gh_mv_clipped.ravel(), self.x_grid, self.uc_values)
        uc_next_interp = flat_interp.reshape(self.gh_mv.shape) ** self._term_gamma


        # 3) Quadrature over GH weights -> expected UC^{gamma} per grid point
        E_UC_gamma = np.dot(uc_next_interp, self.gh_weights)
        # restore to power 1/(1-gamma)
        E_UC_gamma = E_UC_gamma ** (1.0 / self._term_gamma)


        # 4) Consumption growth terms
        mu_c = float(self.cons_process.getLongRunMean())
        sigma_c_sq = float(self.cons_process.getVolatility()) ** 2
        Exp_C = np.exp(mu_c + self.x_grid + 0.5 * self._term_gamma * sigma_c_sq)


        # 5) Inner term and result
        term_inner = (1.0 - self.beta) + self.beta * (Exp_C * E_UC_gamma) ** self._term_psi
        values = term_inner ** (1.0 / self._term_psi)
        return values


    def solve_uc(self) -> Tuple[np.ndarray, int]:
        """Solve for UC using fixed-point iterations of the contraction mapping.


        Returns
        -------
        (uc_values, iters)
        The converged UC values and number of iterations used.
        """
        if self.uc_values is None:
            raise RuntimeError("uc_values must be initialized before solving")
        it = 0
        for it in range(1, self.max_iter + 1):
            new_uc = self._contraction_step()
            metric = float(np.linalg.norm(new_uc - self.uc_values))
            if it % 100 == 0 or metric <= self.tolerance:
                print(f"Iteration {it}, metric={metric}")
            self.uc_values = new_uc
            if metric <= self.tolerance:
                print(f"Converged after {it} iterations (metric={metric})")
                print(f"Success: Solver has Converged. ##### Error: {metric} ; Iteration: {it}")
                return self.uc_values, it
                
        raise RuntimeError("Contraction solver failed to converge within max_iter=%d" % self.max_iter)

    # ----------------------------- pricing --------------------------------
    def bond_price_rf(self, state: float, return_type: str = "raw", gh_deg: int = 10) -> float:
        """Compute the risk-free bond price or yield for a given state.


        Parameters
        ----------
        state : float
        Current state for which to compute the price.
        return_type : str
        'raw' to return price (default) or 'yield' to return continuously compounded yield.
        gh_deg : int
        Degree for multivariate Gauss-Hermite used in the integral.
        """
        self._require_processes()
        if self.uc_values is None or self.x_grid is None:
            raise RuntimeError("Solver must be initialized and UC values set before pricing")

        shocks_bp, weights_bp = gaussHermiteMultivariate(gh_deg, [self.long_run_risk, self.cons_process])
        # shocks_bp shape: (gh_points, n_processes) typically
        # Precompute draws for the first process (long-run risk) at given state using the shock nodes
        z1 = shocks_bp[:, 0]
        x_next_uc = np.asarray(self.long_run_risk.drawGH(state, z1))


        # Continuation value (vectorized quadrature over multivariate weights)
        cont_uc = (np.dot(weights_bp, np.interp(x_next_uc, self.x_grid, self.uc_values) ** (1.0 - self.gamma))) ** (
        1.0 / (1.0 - self.gamma)
        )

        next_uc = np.interp(self.long_run_risk.drawGH(state, z1), self.x_grid, self.uc_values)


        # integrand (vector of size gh_points)
        mu_c = float(self.cons_process.getLongRunMean())
        sigma_c = float(self.cons_process.getVolatility())


        integrands = (
            self.beta
            * np.exp(
                -(1.0 / self.psi) * (mu_c + state)
                - self.gamma * shocks_bp[:, 1]
                - (1.0 / self.psi - self.gamma) * 0.5 * (1.0 - self.gamma) * sigma_c ** 2
            )
            * (next_uc / cont_uc) ** (1.0 / self.psi - self.gamma)
        )


        bond_price = float(np.dot(integrands, weights_bp))
        if return_type.lower() == "yield":
            # return continuously compounded yield (equivalent to -log(price))
            # original code gave: np.exp(-np.log(bondPrice)) - 1 which simplifies to 1/bondPrice - 1
            # but the usual yield r = -log(price) is returned here.
            return -np.log(bond_price)
        return bond_price