from typing import Annotated
from numpy.typing import NDArray
from collections.abc import Callable, Sequence
import numpy
import numpy.typing

class LinebOrbit:
    @property
    def positions(self) -> NDArray[numpy.float64]:
        """Measured Cartesian positions over one imaginary-time period."""

    @property
    def gradients(self) -> NDArray[numpy.float64]:
        """Cartesian energy gradients paired with the measured positions."""

    @property
    def max_abs_residual(self) -> float: ...

    @property
    def rms_residual(self) -> float: ...

    @property
    def max_bead(self) -> int: ...

    @property
    def max_coordinate(self) -> int: ...

class LinebResult:
    @property
    def orbit(self) -> LinebOrbit | None:
        """Bead observations when requested for a rate."""

    @property
    def positions(self) -> NDArray[numpy.float64]:
        """Optimized images shaped (n_images, 3 * n_atoms)."""

    @property
    def action(self) -> float:
        """Spline abbreviated action W."""

    @property
    def half_period(self) -> float:
        """Half period from the action energy derivative."""

    @property
    def half_period_dynamics(self) -> float:
        """Half period from constrained dynamics along the path."""

    @property
    def temperature(self) -> float:
        """Instanton temperature from half_period."""

    @property
    def temperature_dynamics(self) -> float:
        """Instanton temperature from half_period_dynamics."""

    @property
    def log_rate_over_reactant(self) -> float:
        """Projected log flux, or NaN when beads is 0. With molecular=True the translations and rotations of the whole molecule are projected out, and an absolute rate needs their factors."""

    @property
    def search_counts(self) -> dict[str, int]: ...

    @property
    def curvature_evaluations(self) -> int: ...

    @property
    def bead_evaluations(self) -> int: ...

    @property
    def image_hessian_step(self) -> float | None: ...

    @property
    def turning(self) -> object:
        """Measured return-turn agreement in the surface's units, or None."""

    @property
    def negative_modes(self) -> int | None:
        """
        Number of negative retained fluctuation eigenvalues, or None without a rate. It is one, because a rate with another number is an error.
        """

    @property
    def energy_noise(self) -> float | None:
        """
        Standard deviation of the noise in the energies where it decided how finely half_period was measured, or None.
        """

    @property
    def log_rate_path_error(self) -> float | None:
        """
        Estimate of how far log_rate_over_reactant is off because the band is not the orbit of its temperature or its Hessians have an error. Above 0.5 it gives a RuntimeWarning. It holds the change of the action and of the prefactor when the ring takes two steps to the orbit, the error of the number of beads, and log_rate_hessian_error. It is infinite where the band is too far from the orbit to tell. A small value and no warning do not prove the rate right, because two steps may not reach the orbit. None without a rate or where it can't be told.
        """

    @property
    def path_error_is_lower_limit(self) -> bool:
        """
        Whether log_rate_path_error leaves something out, because the change of the prefactor, the error of an odd number of beads or that of the image_hessian_step could not be told, as where the surface fails beside the path, or because noise in the Hessians hides how stiff a direction of the ring is.
        """

    @property
    def log_rate_hessian_error(self) -> float | None:
        """
        The part of log_rate_path_error that comes from the Hessians, by noise in the forces and by the image_hessian_step. For the default step it holds the size of what was taken out. More steps of the band don't help against it. Where noise could turn a direction of the ring down, this direction counts 1.3 or more. Of Hessians that the caller gives, only the noise can be told, and from symmetric ones only for a molecule that moves and turns freely. None where it can't be told.
        """

    @property
    def log_rate_noise_shift(self) -> float | None:
        """
        What log_rate_over_reactant lost because noise in the Hessians raises it on average. A soft vibration that the noise makes softer raises ln k by more than one that it makes stiffer lowers it. Its size also counts in log_rate_hessian_error. 0 below 1e-4, and where the noise is too large to tell it, so that only the error holds it. None without a rate.
        """

    @property
    def ring_relaxed(self) -> bool | None:
        """
        Whether the rate is that of the relaxed ring (True) or that of the band because the ring did not relax (False). None without relax_ring=True or without a rate.
        """

    @property
    def ring_kept_reason(self) -> str:
        """Why the ring did not relax, or an empty text."""

    @property
    def modes(self) -> int | None:
        """
        Fluctuation eigenvalues retained after gauge projection, or None without a rate.
        """

    @property
    def iterations(self) -> int:
        """Optimizer steps taken."""

    @property
    def surface_calls(self) -> dict[str, int]:
        """
        Energy and gradient evaluations of individual configurations, by phase.
        """

    @property
    def optimizer_calls(self) -> int:
        """Surface evaluations for seed preparation and optimizer steps."""

    @property
    def measure_calls(self) -> int:
        """Surface evaluations for path preparation and quadrature."""

    @property
    def dynamics_calls(self) -> int:
        """Surface evaluations of the constrained dynamics."""

    @property
    def rate_calls(self) -> int:
        """Surface evaluations of the harmonic rate, or 0 when beads is 0."""

def lineb_solve(surface: Callable[..., tuple[numpy.typing.NDArray[numpy.float64], numpy.typing.NDArray[numpy.float64]]], positions: numpy.typing.NDArray[numpy.float64], atom_masses: numpy.typing.NDArray[numpy.float64], energy: float, opt_tol: float, perp_tol: float, molecular: bool = False, max_steps: int = 1000, beads: int = 0, spring: float = 0.1, endpoint_scale: float = 0.2, time_step: float = 0.1, max_move: float = 0.2, turning_width: float = 0.001, hbar: float = 1.0, boltzmann: float = 1.0, quadrature_pairs: int = 4, endpoint_kappa: float | None = None, linear_seed: bool = False, endpoint_convergence: bool = False, projected_verlet: bool = False, return_orbit: bool = False, interpolated_force_clock: bool = False, interpolated_hessian: bool = False, image_hessian_step: float | None = None, batch_surface: bool = False, adjacent_alignment: bool | None = None, resolved_fields_json: str | None = None, atomic_numbers: Sequence[int] = (), frozen_atomic_numbers: Sequence[int] = (), frozen_positions: Sequence[float] = (), method: str | None = None, lbfgs_memory: int = 10, lbfgs_h0: float | None = None, fire_variant: str = 'rgmin', quickmin_adapt: bool | None = None, relax_ring: bool = False) -> LinebResult:
    """
    Fixed-energy LI-NEB path and optional harmonic rate. positions is (n_images, 3N). atom_masses is one positive mass per atom; molecular=False expands them to coordinates, molecular=True aligns each image of the free molecule to the one before it. A rate of a free molecule with molecular=False is wrong and gives an error or a RuntimeWarning. adjacent_alignment=False aligns every image to the first one, which makes the action too large when the molecule turns far along the band. The default callback receives one image. With batch_surface=True, surface(x) receives (rows, 3N) and returns (rows,) energies and (rows, 3N) gradients in input order. Call counts count geometries. relax_ring=True takes the rate from the stationary ring next to the band, at the temperature of the band, for two to three times the evaluations of the rate. A band that has converged can leave a soft vibration far from its place, and log_rate_path_error is large then. When the ring does not relax, the rate and its error are those of the band and a RuntimeWarning tells why. beads=0 skips the rate and leaves log_rate_over_reactant as NaN. image_hessian_step=None takes 3e-3 of the Cartesian length of the path and takes out the error of this step, as the Hessian in the middle of the path over twice the step shows it. A given step is used as it is. log_rate_hessian_error tells what noise in the forces and the step do to the rate. A step below 1e-11 times the largest Cartesian coordinate raises RuntimeError. A calculator exception propagates. An unconverged search raises with the C status.
    """

def lineb_rate_from_hessians(surface: Callable[..., tuple[numpy.typing.NDArray[numpy.float64], numpy.typing.NDArray[numpy.float64]]], positions: numpy.typing.NDArray[numpy.float64], atom_masses: numpy.typing.NDArray[numpy.float64], energy: float, beads: int, hessians: numpy.typing.NDArray[numpy.float64], support_indices: Sequence[int] | None = None, molecular: bool = False, hbar: float = 1.0, boltzmann: float = 1.0, quadrature_pairs: int = 4, interpolated_force_clock: bool = False, batch_surface: bool = False, adjacent_alignment: bool | None = None, relax_ring: bool = False) -> LinebResult:
    """
    Evaluate the harmonic quantum TST rate on a converged path using externally supplied Cartesian Hessians at support_indices (containing 0 and n_images - 1). Each Hessian has the axes of its row in positions. A path that has not converged on this surface gives a RuntimeWarning when log_rate_path_error is above 0.5. No warning is no proof that the rate is right, because that estimate follows the band for two steps only and can't tell that the Hessians were taken over a step that is too long. relax_ring=True takes the rate from the stationary ring next to the band, whose Hessians are differences of the forces of surface. When the ring does not relax, the rate is that of the band and a RuntimeWarning tells why.
    """
