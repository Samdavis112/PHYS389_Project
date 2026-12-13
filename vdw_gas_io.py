import h5py
from vdw_gas import VanDerWaalsGas


class VdwWriter:
    def __init__(
        self,
        output_path: str,
        gas: VanDerWaalsGas,
        num_steps: int,
        record_microstates: bool = False,
    ):
        """
        A class to write the output of the ideal gas simulation. (HD5F)
        Parameters
        ----------
        output_path : str
            File path where the output h5 file will be written.

        gas : IdealGas
            The gas object to write about.

        num_steps : int
            The number of steps that will be ran for the gas.
            Sets the array size within h5 file.

        record_microstates : bool
            Should the positions and velocities of individual gas particles be recorded?
            Warning: This can make the output file huge."""

        self.output_path = (
            output_path if output_path.endswith(".h5") else output_path + ".h5"
        )
        self.file = h5py.File(self.output_path, "w")
        self.gas = gas
        self.n_steps = num_steps
        self.record_microstates = record_microstates

        # save metadata about the simulation
        self.file.attrs["NParticles"] = self.gas.n_particles
        self.file.attrs["NSteps"] = num_steps
        self.file.attrs["StepSize_s"] = self.gas.step_size_s
        self.file.attrs["Bounds"] = self.gas.bounds
        self.file.attrs["ParticleMass_kg"] = self.gas.particle_mass
        self.file.attrs["Volume_m3"] = self.gas.volume

        self.file.attrs["Sigma"] = self.gas.sigma
        self.file.attrs["Epsilon"] = self.gas.epsilon
        self.file.attrs["a"] = self.gas.a
        self.file.attrs["b"] = self.gas.b
        self.file.attrs["is_ideal_gas"] = int(self.gas.is_ideal_gas)
        self.file.attrs["gas_name"] = self.gas.gas_name
        self.file.attrs["cutoff_distance_sigma"] = self.gas.cutoff_distance_sigma

        # initalise writer and file on disk
        self.current_step = 0
        self.create_datasets()

    def create_datasets(self):
        """Initalise the datasets to be written to each step."""
        if self.record_microstates:
            self.positions = self.file.create_dataset(
                "Positions",
                shape=(self.n_steps, self.gas.n_particles, 3),
                dtype="float64",
            )
            self.velocities = self.file.create_dataset_like(
                "Velocities", self.positions
            )

        self.pressures = self.file.create_dataset(
            "Pressures", shape=(self.n_steps,), dtype="float64"
        )
        self.calculated_pressures = self.file.create_dataset_like(
            "TheoryPressures", self.pressures
        )
        self.temperatures = self.file.create_dataset_like(
            "Temperatures", self.pressures
        )
        self.potentials = self.file.create_dataset_like(
            "PotentialEnergy", self.pressures
        )
        self.times = self.file.create_dataset_like("Times", self.pressures)

    def write_step(self):
        """Append the current gas step data to the HDF5 file."""
        if self.record_microstates:
            self.positions[self.current_step] = self.gas.positions
            self.velocities[self.current_step] = self.gas.velocities

        self.pressures[self.current_step] = self.gas.pressure
        self.calculated_pressures[self.current_step] = self.gas.van_der_waals_pressure()

        self.potentials[self.current_step] = self.gas.potential_energy
        self.temperatures[self.current_step] = self.gas.temperature

        self.times[self.current_step] = self.gas.time

        self.current_step += 1

    def close(self):
        """Close the h5 file and finalise it."""
        self.file.close()

    def __enter__(self):
        """Open this object with the 'with' command."""
        return self

    def __exit__(self, exc_type, exc, tb):
        """Close this object with the 'with' command."""
        self.file.close()

        # dont error handle, crash ungracefully to prevent silent errors.
        return False


class VdwReader:
    def __init__(self, path: str):
        """
        A class to read the output of the ideal gas simulation. (HD5F)
        Parameters
        ----------
        path : str
            where the output h5 file is."""

        self.path = path if path.endswith(".h5") else path + ".h5"
        self.file = h5py.File(self.path, "r")

    def close(self):
        """Close the h5 file."""
        self.file.close()

    def __enter__(self):
        """Open this object with the 'with' command."""
        return self.file

    def __exit__(self, exc_type, exc, tb):
        """Close this object with the 'with' command."""
        self.file.close()

        return False  # dont error handle, crash ungracefully.
