from enum import Enum

import matplotlib
from matplotlib.animation import FuncAnimation
from matplotlib.figure import Figure
import numpy as np
import pandas as pd

from vdw_gas import VanDerWaalsGas
from vdw_gas_io import VdwReader

# To force matplotlib to use framework that can run on (background)
# threads.
matplotlib.use("Agg")


class plot_types(Enum):
    TRAJECTORIES = "T"
    SPEEDS = "S"
    ENERGY = "E"
    PRESSURE = "P"
    MULTI_PT = "PT"
    MULTI_PV = "PV"


def calculate_moving_average(
    pressures: np.ndarray, times: np.ndarray, window_width: int = 100
):
    """Calculate the moving average of some data.

    Parameters
    ----------
    pressures : ndarray
        The input data

    times : ndarray
        The time axis of the data

    window_width : int
        width of the moving average

    Returns
    -------
    moving_average, times : ndarray, ndarray
        The moving average of pressures and the corrected time array"""
    # ensure window width is at most half of the total width.
    window_width = np.min([window_width, int(len(pressures) / 2)])

    # Calculate moving average using convolution.
    moving_avg = np.convolve(pressures, np.ones(window_width), "valid") / window_width

    # moving average shrinks arrays, so need to alter time array
    trim_amount = window_width - 1
    start_index = trim_amount // 2
    end_index = len(times) - (trim_amount - start_index)
    times_valid = times[start_index:end_index]

    return moving_avg, times_valid


def animate_gas(
    simulation_data_path: str,
    output_path: str = "out.mp4",
):
    """Animate the gas from a list of states. Best only
    for a very small number of particles.

    Parameters
    ----------
    simulation_data_path : str
        The output data file path of the computation.

    output_path : str
        The path the save the plot to.

    Returns
    -------
    message : str | None
        Error message, or None."""
    with VdwReader(simulation_data_path) as simulation_data:
        keys = simulation_data.keys()
        bounds = simulation_data.attrs["Bounds"]

        if "Positions" not in keys:
            return "Cannot animate gas, as microstates not recorded."

        positions = simulation_data["Positions"][:]
        n_steps, n_particles, _ = positions.shape  # (steps, particles, 3)

        # Initalise the figure and axes
        fig = Figure(figsize=(10, 10))
        ax = fig.add_subplot(projection="3d")
        ax.set_xlim(0, float(bounds[0]))
        ax.set_ylim(0, float(bounds[1]))
        ax.set_zlim(0, float(bounds[2]))
        ax.set_xlabel("X (m)")
        ax.set_ylabel("Y (m)")
        ax.set_zlabel("Z (m)")

        # Create animations and define animation function.
        animations = [ax.plot([], [], [], ".") for _ in range(n_particles)]

        def Anim(frame):  # runs each frame
            # for each particle extract x y and z coordinates as a list over timesteps and plot.

            minFrame = max(0, frame - 1)

            for i in range(n_particles):
                xs = positions[minFrame:frame, i, 0]
                ys = positions[minFrame:frame, i, 1]
                zs = positions[minFrame:frame, i, 2]

                animations[i][0].set_data(xs, ys)
                animations[i][0].set_3d_properties(zs)

        # create animation
        animation = FuncAnimation(
            fig, func=Anim, frames=int(n_steps), interval=10, repeat=False
        )

        # save animation.
        animation.save(output_path)


def plot_gas(simulation_data_path: str, output_path: str = "ParticleTrajectories.pdf"):
    """Plot the gas trajectories over the simulation.

    Parameters
    ----------
    simulation_data_path : str
        Path to the output data of the computation.

    output_path : str
        The path the save the plot to.

    Returns
    -------
    message : str | None
        Error message, or None."""

    with VdwReader(simulation_data_path) as simulation_data:
        keys = simulation_data.keys()
        bounds = np.array(simulation_data.attrs["Bounds"])

        if "Positions" not in keys:
            return "Cannot plot gas, as microstates not recorded."

        positions = simulation_data["Positions"][:]
        n_steps, n_particles, _ = positions.shape  # (steps, particles, 3)

        # Initalise the figure and axes
        fig = Figure(figsize=(10, 10))
        ax = fig.add_subplot(projection="3d")
        ax.set_xlim(0, float(bounds[0]))
        ax.set_ylim(0, float(bounds[1]))
        ax.set_zlim(0, float(bounds[2]))
        ax.set_xlabel("X (m)")
        ax.set_ylabel("Y (m)")
        ax.set_zlabel("Z (m)")

        # for each particle extract x y and z coordinates as a list over timesteps and plot.
        for i in range(n_particles):
            xs = positions[:, i, 0]
            ys = positions[:, i, 1]
            zs = positions[:, i, 2]

            ax.plot(xs, ys, zs)

        # save animation.
        fig.savefig(output_path, bbox_inches="tight")


def plot_total_momentum(
    simulation_data_path: str, output_path: str = "TotalMomentum.pdf"
):
    """Plot the total gas momentum over the entire simulation.

    Parameters
    ----------
    simulation_data_path : str
        The output data path of the computation.

    output_path : str
        The path the save the plot to.

    Returns
    -------
    message : str | None
        Error message, or None."""
    with VdwReader(simulation_data_path) as simulation_data:
        keys = simulation_data.keys()
        mass = float(simulation_data.attrs["ParticleMass_kg"])

        if "Positions" not in keys:
            return "Cannot plot gas momentum, as microstates not recorded."

        velocities = simulation_data["Velocities"][:]
        particle_speeds = np.linalg.norm(velocities, axis=2)
        momentum_per_step = np.sum(particle_speeds, axis=1) * mass

        fig = Figure(figsize=(10, 7))
        ax = fig.add_subplot()
        ax.set_ylabel("Total Momentum (kg m/s)")
        ax.set_xlabel("Step")

        ax.plot(momentum_per_step[:])
        fig.savefig(output_path, bbox_inches="tight")


def plot_total_energy(simulation_data_path: str, output_path: str = "TotalE.pdf"):
    """Plot the total gas kinetic energy over the entire simulation.

    Parameters
    ----------
    simulation_data_path : str
        The output data path of the computation.

    output_path : str
        The path the save the plot to.

    Returns
    -------
    message : str | None
        Error message, or None."""

    with VdwReader(simulation_data_path) as simulation_data:
        keys = simulation_data.keys()
        mass = float(simulation_data.attrs["ParticleMass_kg"])

        if "Positions" not in keys:
            return "Cannot plot gas kinetic energy, as microstates not recorded."

        velocities = simulation_data["Velocities"][:]

        particle_speeds = np.linalg.norm(velocities, axis=2)
        ke_per_step = 0.5 * (np.sum(particle_speeds**2, axis=1)) * mass  # 0.5 mv^2
        potential_energy = simulation_data["PotentialEnergy"][:]

        # calculate total energy
        total_energy = ke_per_step + potential_energy
        delta_energy = [
            total_energy[i] - total_energy[0] for i in range(len(total_energy))
        ]

        fig = Figure(figsize=(20, 7))

        ax, plt2 = fig.subplots(1, 2)
        ax2 = ax.twinx()

        ax.set_ylabel(r"Kinetic Energy (J)", color="k")
        ax2.set_ylabel(r"Potential Energy (J)", color="b")
        ax.set_xlabel("Step")

        ax.plot(ke_per_step, "k", label="Kinetic Energy")
        ax2.plot(potential_energy, "b", label="Potential Energy")

        plt2.set_ylabel(r"Total Energy Change (J)")
        plt2.set_xlabel("Step")
        plt2.plot(delta_energy)

        fig.savefig(output_path, bbox_inches="tight")


def plot_pressure(simulation_data_path: str, output_path: str = "Pressure_Graph.pdf"):
    """Plot and save a pressure against step graph for the simulation.

    Parameters
    ----------
    simulation_data_path : str
        The output data path of the computation.

    output_path : str
        Where to save the figure to."""
    with VdwReader(simulation_data_path) as simulation_data:
        is_ideal_gas = bool(simulation_data.attrs["is_ideal_gas"])

        fig = Figure(figsize=(10, 7))
        ax = fig.add_subplot()
        ax.set_ylabel("Pressure (pa)")
        ax.set_xlabel("Time (s)")

        theory_pressure_label = (
            r"$P=Nk_BT/V$"
            if is_ideal_gas
            else r"$P=\frac{Nk_BT}{V-Nb}-\frac{aN^2}{V^2}$"
        )

        times = simulation_data["Times"][:]
        ax.plot(times, simulation_data["Pressures"][:], label="Gas Pressure")
        ax.plot(
            times, simulation_data["TheoryPressures"][:], label=theory_pressure_label
        )

        ax.legend()
        fig.savefig(output_path, bbox_inches="tight")


def plot_moving_average_pressure(
    simulation_data_path: str,
    window_width: int,
    output_path: str = "Pressure-Step-Avg_Graph.pdf",
):
    """Plot and save a pressure against step graph for the simulation. Uses a moving average.

    Parameters
    ----------
    simulation_data_path : str
        The output data path of the computation.

    window_width : int
        The number of steps to moving average the pressure over.

    output_path : str
        Where to save the figure to."""
    with VdwReader(simulation_data_path) as simulation_data:
        is_ideal_gas = bool(simulation_data.attrs["is_ideal_gas"])

        fig = Figure(figsize=(10, 7))
        ax = fig.add_subplot()
        ax.set_ylabel("Pressure (pa)")
        ax.set_xlabel("Time (s)")

        theory_pressure_label = (
            r"$P=Nk_BT/V$"
            if is_ideal_gas
            else r"$P=\frac{Nk_BT}{V-Nb}-\frac{aN^2}{V^2}$"
        )

        # read pressures from file
        wall_pressures = simulation_data["Pressures"][:]
        theory_pressures = simulation_data["TheoryPressures"][:]
        times = simulation_data["Times"][:]

        wp_moving_avg, times_valid = calculate_moving_average(
            wall_pressures, times, window_width
        )
        tp_moving_avg, _ = calculate_moving_average(
            theory_pressures, times, window_width
        )

        ax.plot(times_valid, wp_moving_avg, label="Gas Pressure")
        ax.plot(times_valid, tp_moving_avg, label=theory_pressure_label)

        ax.legend()
        fig.savefig(output_path, bbox_inches="tight")


def plot_gas_speeds(
    simulation_data_path: str, output_path: str = "GasSpeeds.pdf", n_bins: float = 100
):
    """Plot the gas speed (velocity magnitude) over the simulation.

    Parameters
    ----------
    simulation_data_path : str
        The output data path of the computation.

    output_path : str
        The path the save the plot to.

    n_bins : int
        The number of the bins to use in the histogram.

    Returns
    -------
    message : str | None
        Error message, or None."""

    with VdwReader(simulation_data_path) as simulation_data:
        keys = simulation_data.keys()
        mass = float(simulation_data.attrs["ParticleMass_kg"])
        n_particles = int(simulation_data.attrs["NParticles"])

        if "Positions" not in keys:
            return "Cannot plot gas speed, as microstates not recorded."

        # velocities = (step, particle, xyz)
        velocities = simulation_data["Velocities"][:]
        temperatures = simulation_data["Temperatures"][:]

        # particle_speeds averaged over all steps.
        particle_speeds = np.mean(
            np.sort(np.linalg.norm(velocities, axis=2), axis=1), axis=0
        )
        max_speed = np.max(particle_speeds)
        bin_width = max_speed / n_bins
        inital_temperature = temperatures[0]

        # Setup figure
        fig = Figure(figsize=(10, 7))
        ax = fig.add_subplot()
        ax.set_ylabel("Count")
        ax.set_xlabel("Velocity (m/s)")

        # Calcuate maxwell boltzmann distribution.
        velocity_linspace = np.linspace(0, max_speed, n_bins)
        mb_speeds = (
            bin_width
            * n_particles
            * VanDerWaalsGas.maxwell_boltzmann_pd(
                velocity_linspace, mass, inital_temperature
            )
        )

        # Plot this against the simulation velocities. (Scatter for clarity that it is not a PD anymore)
        ax.hist(
            particle_speeds,
            bins=n_bins,
            label="Simulation Velocities",
            density=False,
            color="blue",
            alpha=0.6,
        )
        ax.plot(
            velocity_linspace,
            mb_speeds,
            "red",
            label=f"$T_{{inital}}$={inital_temperature}K MB Distribution",
        )
        ax.scatter(velocity_linspace, mb_speeds, s=8, c="red")

        ax.legend()
        fig.savefig(output_path, bbox_inches="tight")


def plot_pv_diagram(
    simulation_data_paths: list[str], output_path: str = "PV_Diagram.pdf"
):
    """Use all multiple h5 files to plot a PV diagram.

    Parameters
    ----------
    simulation_data_paths: list[str]
        A list of (string) paths to h5 files

    output_path : str
        Where to save the figure."""
    fig = Figure(figsize=(10, 7))
    ax = fig.add_subplot()
    ax.set_ylabel("Pressure (pa)")
    ax.set_xlabel(r"1/Volume (nm$^{-3}$)")

    pressures = []
    inverse_volumes = []

    for data_path in simulation_data_paths:
        with VdwReader(data_path) as data:
            volume_nm3 = float(data.attrs["Volume_m3"]) * (1e9) ** 3
            pressure = np.mean(data["Pressures"][:])

            pressures.append(pressure)
            inverse_volumes.append(1 / volume_nm3)

    df = pd.DataFrame(
        {"Pressures": pressures, "Inv_Volumes": inverse_volumes}
    ).sort_values(by=["Inv_Volumes"])

    ax.plot(df["Inv_Volumes"], df["Pressures"], "-b")
    ax.scatter(df["Inv_Volumes"], df["Pressures"], c="b")
    fig.savefig(output_path, bbox_inches="tight")


def plot_pt_diagram(
    simulation_data_paths: list[str], output_path: str = "PT_Diagram.pdf"
):
    """Use all multiple h5 files to plot a PT diagram.

    Parameters
    ----------
    simulation_data_paths: list[str]
        A list of (string) paths to h5 files

    output_path : str
        Where to save the figure."""
    fig = Figure(figsize=(10, 7))
    ax = fig.add_subplot()
    ax.set_ylabel("Pressure (pa)")
    ax.set_xlabel("Temperature (K)")

    pressures = []
    temperatures = []

    for data_path in simulation_data_paths:
        with VdwReader(data_path) as data:
            temperature = np.mean(data["Temperatures"][:])
            pressure = np.mean(data["Pressures"][:])

            pressures.append(pressure)
            temperatures.append(temperature)

        df = pd.DataFrame(
            {"Pressures": pressures, "Temperatures": temperatures}
        ).sort_values(by=["Temperatures"])

    ax.plot(df["Temperatures"], df["Pressures"], "-b")
    ax.scatter(df["Temperatures"], df["Pressures"], c="b")
    fig.savefig(output_path, bbox_inches="tight")
