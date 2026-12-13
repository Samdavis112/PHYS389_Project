from enum import Enum
from typing import Any, Callable

import numpy as np
from numba import njit
import pandas as pd
from scipy.constants import Boltzmann as kB
from scipy.constants import atomic_mass as u


# Gas Parameters from
# - https://doi.org/10.1017/CBO9780511800603.025
# - https://onesearch.lancaster-university.uk/permalink/44LAN_INST/8ucubm/alma9930727384101221
class supported_gasses(Enum):
    ARGON = "Ar"
    HELIUM = "He"
    HYDROGEN = "H2"
    NITROGEN = "N2"
    OXYGEN = "O2"
    WATER = "H2O"


# Compiles to C on first call.
@njit(fastmath=False, parallel=False)
def compute_vdw_accelerations_potentials_numba(
    positions: np.ndarray,
    mass: float,
    epsilon: float,
    sigma: float,
    cutoff_dist_sigma: float = 3,
) -> np.ndarray:
    """Calculates the interparticle forces and potential energy within the gas using Lennard-Jones potentials.
    Ran with numba to achieve C speeds. Uses Newtons III law to save 50% of computation. Only
    valid for pure gases with singular epsilon and sigma.

    Parameters
    ----------
    positions : ndarray
        The positions array of the molecules in the gas.

    mass : float
        (kg) of the molecules.

    epsilon : float
        (J) The depth of the LJ potential of the gas.

    sigma : float
        (m) the distance at which the LJ potential fall to zero, of the gas.

    cutoff_dist_sigma : float
        The distance of where to neglect LJ forces beyond for computational speed. In units of sigma.

    Returns
    -------
    accelerations, potential_energy : ndarray, float
        The acelerations of the particles (in the same order as in positions array)"""

    n_particles = positions.shape[0]
    forces = np.zeros_like(positions)  # shape(particle, xyz)
    potential_energy = 0

    # Get constants here to avoid recalculating in the loop
    # Force/r = -dU/dr / r = 24 * epsilon * (2*(sigma/r)^12-(sigma/r)^6) / r^2
    sigma6 = sigma**6
    force_const = 24.0 * epsilon  # factor from dU/dr
    potential_const = 4.0 * epsilon
    cutoff_sq_sigma = cutoff_dist_sigma**2

    # Loop over unique pairs only (i to n, j from i+1 to n)
    for i in range(n_particles):
        for j in range(i + 1, n_particles):
            # avoid slicing for performance reasons.
            # ~25x faster after testing!
            dx = positions[i, 0] - positions[j, 0]
            dy = positions[i, 1] - positions[j, 1]
            dz = positions[i, 2] - positions[j, 2]
            r_square = dx * dx + dy * dy + dz * dz

            # Ignore particles outside our cutoff radius
            if r_square == 0.0 or r_square > cutoff_sq_sigma:
                continue

            # Lennard-Jones force calculation
            sr2 = 1.0 / r_square
            sr6 = sr2 * sr2 * sr2 * sigma6
            sr12 = sr6 * sr6

            # Force magnitude divided by distance (F/r)
            f_by_r = force_const * (2.0 * sr12 - sr6) * sr2
            potential_energy += potential_const * (sr12 - sr6)

            # Newtons 3rd: only need to calculate half of all forces.
            forces[i, 0] += f_by_r * dx
            forces[i, 1] += f_by_r * dy
            forces[i, 2] += f_by_r * dz

            forces[j, 0] -= f_by_r * dx
            forces[j, 1] -= f_by_r * dy
            forces[j, 2] -= f_by_r * dz

    return forces / mass, potential_energy


def assign_and_enforce(
    value: Any,
    variable_name: str,
    valid_types: tuple[type] | type,
    condition: Callable = None,
) -> Any:
    """Checking input parameters based on type and a custom condition.

    Parameters
    ----------
    value : Any
        The value to check and assign (return).

    variable_name : str
        What to call the variable in the ValueError.

    valid_types: type | tuple[type]
        The type (or tuple of) to ensure value is. Raises ValueError if not.

    condition : Callable
        A condition to ensure value meets. Raises ValueError if not.

    Returns
    -------
    value : Any
        The parameter value."""

    # check if type of value is in list of types
    if not isinstance(value, valid_types):
        raise ValueError(
            f"[{variable_name}] is incorrect type. (VanDerWaalsGas.__init__())"
        )

    # if extra condition provided, ensure it is true.
    if (condition is not None) and (not condition(value)):
        raise ValueError(
            f"[{variable_name}] failed condition. (VanDerWaalsGas.__init__())"
        )

    return value


class VanDerWaalsGas:
    def __init__(
        self,
        particle_count: int,
        step_size_s: float,
        temperature_kelvin: float = 300.0,
        bounds: list | np.ndarray = [1.0, 1.0, 1.0],
        gas_name: str = "N2",
        is_ideal_gas: bool = False,
        cutoff_distance_sigma: float = 3.0,
        gas_param_file: str = "gas_parameters.csv",
    ):
        """Initalise the Van der Waal gas. This model used the Lennard-Jones
        potential for approximating the particle interactions. This potential is:
        U(r)=4*epsilon*[(sigma/r)^12-(sigma/r)^6]. This approximates the behaviour of
        P = (N*kB*T) / (V-N*b) - a*N^2/V^2 where a, b are the molecular Van der Waals constants.

        Parameters
        ----------
        particle_count : int
            The number of particles to generate in the gas.

        step_size_s : float
            The time to step through each step.

        temperature_kelvin : float
            The temperature to initalise the gas at.

        bounds : list | ndarray
            The x,y,z positions (meters) to set the walls of the gas at. There are also walls at x=y=z=0.

        gas_name : str
            The name of the gas to simulate. See supported_gasses[].

        is_ideal_gas : bool
            Force model to behave as ideal gas. Ignore interparticle collisions.

        cutoff_distance_sigma : float
            The cutoff distance to neglect Van der Waals forces. In units of sigma.

        gas_param_file : str
            Path to the file with gas information."""

        # Any errors or messages appended here to be printed by interface.
        self.message_queue = []
        self.abort = False

        ##################### Assign simulation parameters #####################
        # n_particles must be an int and positive
        self.n_particles = assign_and_enforce(
            particle_count, "particle_count", int, lambda v: v >= 0
        )
        # step_size_s must be a float and positive
        self.step_size_s = assign_and_enforce(
            step_size_s, "step_size_s", float, lambda v: v >= 0
        )
        # temperature must be a float and positive
        self.temperature = assign_and_enforce(
            temperature_kelvin, "temperature_kelvin", float, lambda v: v >= 0
        )
        # bounds must be array or list and all positive
        bounds = assign_and_enforce(
            bounds, "bounds", (list, np.ndarray), lambda arr: all(x > 0 for x in arr)
        )
        self.bounds = np.array(bounds, dtype=np.float64)
        # gas_name must be string and in supported gasses
        self.gas_name = assign_and_enforce(
            gas_name,
            "gas_name",
            str,
            lambda v: v in (item.value for item in supported_gasses),
        )
        #  is_ideal_gas must be bool
        self.is_ideal_gas = assign_and_enforce(is_ideal_gas, "is_ideal_gas", bool)
        # gas_param_file must be str
        self.gas_param_file = assign_and_enforce(gas_param_file, "gas_param_file", str)
        # cutoff_distance_sigma must be float and positive
        self.cutoff_distance_sigma = assign_and_enforce(
            cutoff_distance_sigma, "cutoff_distance_sigma", float, lambda v: v > 0
        )
        ########################################################################

        self.pressure = None
        self.potential_energy = 0
        self.volume = bounds[0] * bounds[1] * bounds[2]  # Volume = L*W*H
        self.total_wall_area = 2 * (
            bounds[0] * bounds[1] + bounds[0] * bounds[2] + bounds[1] * bounds[2]
        )

        # Given self.gas_name, get gas parameters
        self.particle_mass, self.a, self.b, self.epsilon, self.sigma = (
            self.read_gas_parameters()
        )

        if self.is_ideal_gas:
            self.a, self.b = 0.0, 0.0  # true for ideal gas.

        # set inital positions, velocities and accelerations.
        self.positions = self.get_inital_positions(self.bounds, self.n_particles)
        self.velocities = self.generate_velocites(
            self.temperature, self.n_particles, self.particle_mass
        )
        self.accelerations = np.zeros_like(self.positions)
        self.time = 0.0

        # Ensure requested gas and sim setup work physically.
        self.check_setup()

    def update_positions(self) -> list[bool]:
        """Move the particles due to the time step, reflect from the wall if neccessary and return a mask of particles that did reflect.

        Returns
        -------
        was_collision : list[bool]
            An array of bools determining if the i'th particle was reflected from a wall."""

        # Calculate new positions
        new_positions = self.positions + self.velocities * self.step_size_s

        # Create masks to determine collisions
        hit_outer_walls = new_positions > self.bounds
        hit_inner_walls = new_positions < 0.0

        # Upper reflections: bounds-(newPos-bounds) = 2*bounds-newPos
        # Lower reflections: 0-(newPos-0) = -newPos
        new_positions = np.where(
            hit_outer_walls, 2 * self.bounds - new_positions, new_positions
        )
        new_positions = np.where(hit_inner_walls, -new_positions, new_positions)

        self.positions = new_positions

        was_collision = hit_outer_walls | hit_inner_walls
        return was_collision

    def step(self):
        """Step all particles in the gas by a time. Calculates pressure exerted and sets self.pressure
        accordingly. Uses (double half stepped) Leap Frog algorithm. (See art of molecular
        simulation 2.3.4 to 2.3.6)
        """
        # Half step update velocities
        self.velocities += 0.5 * self.accelerations * self.step_size_s

        # Move the particles (with reflection) and get a mask of particles that collided with wall.
        was_collision = self.update_positions()

        # Get only velocities of particles that bounced, then calculate dp = sum(2mv)
        relevant_velocities = self.velocities[was_collision]
        delta_momentum = np.sum(np.abs(2 * self.particle_mass * relevant_velocities))

        # Invert the relevant velocities
        self.velocities[was_collision] *= -1

        # Calculate interparticle interactions
        if not self.is_ideal_gas:
            new_accelerations, self.potential_energy = (
                compute_vdw_accelerations_potentials_numba(
                    self.positions,
                    self.particle_mass,
                    self.epsilon,
                    self.sigma,
                    self.cutoff_distance_sigma,
                )
            )
        else:
            new_accelerations = np.zeros_like(self.accelerations)
            self.potential_energy = 0

        # Update acceleration and do second velocity step
        self.velocities += 0.5 * new_accelerations * self.step_size_s
        self.accelerations = new_accelerations

        # Calculate pressure of gas on walls:  P = F/A = dp/dt * 1/A
        self.pressure = delta_momentum / (self.step_size_s * self.total_wall_area)

        # Update time and temperature
        self.time += self.step_size_s
        self.measure_temperature()

    def van_der_waals_pressure(self) -> float:
        """Calculate the pressure of the system using the van der waals
        formula. Returns ideal gas law pressure if self.is_ideal_gas is true.

        Returns
        -------
        pressure : float
            The pressure of the gas."""

        if self.is_ideal_gas:
            return self.ideal_gas_law_pressure()

        pressure = (self.n_particles * kB * self.temperature) / (
            self.volume - self.n_particles * self.b
        ) - (self.a * self.n_particles**2 / self.volume**2)

        return pressure

    def ideal_gas_law_pressure(self) -> float:
        """Calculate the pressure of the system using the ideal gas law (p=NkBT/V).

        Returns
        -------
        pressure : float
            The pressure of the gas."""

        return (self.n_particles * kB * self.temperature) / self.volume

    def measure_temperature(self):
        """Use the equipartition theorem to calculate the temperature of the gas. Sets self.temperature."""
        self.temperature = (self.particle_mass * np.sum(self.velocities**2)) / (
            3 * self.n_particles * kB
        )

    @staticmethod
    def generate_velocites(
        temperature: float, count: int, particle_mass: float
    ) -> np.ndarray:
        """Generate velocities for a number of particles following the Maxwell Boltzmann distribution.
        Method detailed in introduction of https://arxiv.org/pdf/1305.5226.

        Parameters
        ----------
        temperature : float
            The temperature (in kelvin) of the gas to generate the MB distribution for.

        count : int
            The number of velocities to generate.

        particle_mass : float
            The mass of the particles that are having their velocities set.

        Returns
        -------
        velocities : ndarray
            An ndarray containing component arrays of velocites (m/s) of each particle"""

        # Standard deviation
        sigma = np.sqrt(kB * temperature / particle_mass)

        # normally distributed around v=0 m/s
        vx = np.random.normal(0, sigma, count)
        vy = np.random.normal(0, sigma, count)
        vz = np.random.normal(0, sigma, count)

        return np.column_stack((vx, vy, vz))

    @staticmethod
    def maxwell_boltzmann_pd(
        velocity_arr: np.ndarray, particle_mass: float, temperature: float
    ) -> np.ndarray:
        """Given an array of velocities, find the probability density of particles
        at that speed given MB parameters.

        Parameters
        ----------
        velocity_arr : ndarray
            An array of velocities in m/s.

        particle_mass : float
            The mass of the particles.

        temperature : float
            The temperature of the system.

        Returns
        -------
        f_v : array
            An array with same length as velocity_arr with the associated
            probabilities."""

        # Calculate the MB probability density for each speed
        term1 = (particle_mass / (2 * np.pi * kB * temperature)) ** (3 / 2)
        term2 = 4 * np.pi * velocity_arr**2
        term3 = np.exp(-(particle_mass * velocity_arr**2) / (2 * kB * temperature))
        f_v = term1 * term2 * term3

        return f_v

    @staticmethod
    def get_inital_positions(bounds: np.ndarray, n_particles: int) -> np.ndarray:
        """Generates an array of positions in meters from origin within the box bounds.
        Uniformally spaced to avoid particles getting too close on their creation.

        Parameters
        ----------
        bounds : ndarray
            The bounds of the box. From (0,0,0) to bounds.

        n_particles : int
            The number of particles to distribute.

        Returns
        -------
        positions : np.ndarray
            An array of position vectors (x,y,z) from the origin."""

        # calculate how many particles per axis
        n_per_side = int(np.ceil(n_particles ** (1 / 3)))
        spacing = bounds / n_per_side

        # distribute over each axis
        coords = [
            np.linspace(spacing[i] / 2, bounds[i] - spacing[i] / 2, n_per_side)
            for i in range(3)
        ]

        # project into 3D
        X, Y, Z = np.meshgrid(coords[0], coords[1], coords[2], indexing="ij")

        # Flatten the 3D grid into a list of(x, y, z) coordinates
        all_positions = np.vstack([X.flatten(), Y.flatten(), Z.flatten()]).T

        # Randomly select the required number of positions from the grid
        # This prevents large empty planes at the boundaries of the box
        # when there are too many positions.
        rng = np.random.default_rng()
        selected_indices = rng.choice(
            len(all_positions), size=n_particles, replace=False
        )

        # return only that as many coordinates as particles.
        return all_positions[selected_indices]

    def read_gas_parameters(self) -> tuple:
        """Get the parameters for the requested gas used in the simulation.

        Returns
        -------
        parameters : tuple
            The parameters read from the file"""

        df = pd.read_csv(self.gas_param_file)

        # Get correct parameters
        results = df[df["name"] == self.gas_name]

        if results.empty:
            raise ValueError("Requested gas not supported.")

        gas_params = results.iloc[0]

        mass_kg = float(gas_params["mass_u"]) * u
        a = float(gas_params["a_Pa_m6"])
        b = float(gas_params["b_m3"])
        epsilon = float(gas_params["epsilon_J"])
        sigma = float(gas_params["sigma_m"])

        return mass_kg, a, b, epsilon, sigma

    def check_setup(self):
        """Ensure that reasonable parameters have been selected by the user. Warn
        if not and raise error if unphysical scenario requested.

        Currently checking for:
        - High or invalid Occupancy
        - Too high timestep
        """

        # ================ Check Occupancy ================
        total_gas_volume = self.b * self.n_particles
        occupancy_ratio = total_gas_volume / self.volume

        if occupancy_ratio > 1:
            self.message_queue.append(
                "ERROR: Gas effective volume is bigger than container."
            )
            self.abort = True

        elif occupancy_ratio > 0.05:
            self.message_queue.append(
                f"WARNING: High density (Occupancy: {occupancy_ratio:.1%}> 5%), Van der Waals model may not be accurate."
            )

        # ================ Check Timestep ================
        speeds = np.linalg.norm(self.velocities, axis=1)
        largest_inital_movement = np.max(speeds) * self.step_size_s

        # if the particle can move more than 30% through the LJ potential in
        # a single step, timestep too high:
        fraction = largest_inital_movement / self.sigma
        advised_timestep = (
            (0.05 * self.sigma) / largest_inital_movement * self.step_size_s
        )

        if fraction >= 0.1:
            self.message_queue.append(
                "WARNING: Timestep is quite high. Expect particles to get too close and for forces to become unphysical."
            )
            self.message_queue.append(f"Advised timestep: {advised_timestep:.1}s")
        elif fraction >= 0.3:
            self.message_queue.append(
                f"ERROR: Timestep is too high. A particle has moved ({fraction:.1} sigma) in a single step."
            )
            self.message_queue.append(f"Advised timestep: {advised_timestep:.1}s")
            self.abort = True
