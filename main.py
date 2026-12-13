import os
import threading
from enum import Enum

from textual.app import App, ComposeResult
from textual.containers import Grid, Horizontal, Vertical
from textual.widgets import Input, Select, Checkbox, Button, Log, Label

import vdw_gas as vdwg
from vdw_gas_io import VdwWriter
import gas_plotting as gp


class GasSim(App):
    # CSS to create UI grid.
    CSS = """ 
    #settings {
        layout: grid;
        grid-size: 6;
        grid-columns: 30 25 30 25 30 25;
        height: auto; 
    }
    Label {
        padding-top: 1;
        text-align: right;
        padding-right: 1;
    }
    .row {
        layout: horizontal;
        height: auto;
    }
    Select {
        width: 25;
    }
    """

    def __init__(self):
        """A class for managing the simulation. Runs in a TUI (terminal user
        interface). Supports threading to prevent UI lockup."""
        super().__init__()  # call parents constructor FIRST

        os.chdir(os.path.dirname(__file__))
        self.output_folder = os.path.join(os.path.dirname(__file__), "Output")

        self.output_file = os.path.join(self.output_folder, "SimulationData.h5")
        os.makedirs(self.output_folder, exist_ok=True)

        self.gas = None

    @staticmethod
    def enum_to_select_options(input: Enum) -> list:
        """Convert an enum to a list suitable for the "options" parameter of textual.Select

        Parameters
        ----------
        input : enum
            The enum to convert

        Returns
        -------
        options : list
            of format [("name", "value"), ...]"""

        return [(item.name.lower().capitalize(), item.value) for item in input]

    def compose(self) -> ComposeResult:
        """Buid the user interface using widgets."""

        # Get the list of gasses and plots to offer.
        gases = vdwg.supported_gasses
        plots = gp.plot_types

        with Vertical(id="main-container"):
            with Grid(id="settings"):
                yield Label("Number of Steps:")
                yield Input(value="1000", id="n_steps")

                yield Label("Number of Particles:")
                yield Input(value="10000", id="n_particles")

                yield Label("Gas:")
                yield Select(
                    options=self.enum_to_select_options(gases),
                    value="H2O",
                    id="gas_type",
                )

                yield Label("Temperature (K):")
                yield Input(value="300", id="temperature")

                yield Label("Step Size (fs):")
                yield Input(value="1", id="step_size_fs")

                yield Label("Microstates:")
                yield Checkbox("Store on disk", value=True, id="store_microstates")

                yield Label("Length X (nm):")
                yield Input(value="50.0", id="box_x")

                yield Label("Length Y (nm):")
                yield Input(value="50.0", id="box_y")

                yield Label("Length Z (nm):")
                yield Input(value="50.0", id="box_z")

                yield Label("Is ideal gas:")
                yield Checkbox("Ideal Gas", value=False, id="ideal_gas")

                yield Label("Cutoff Radius (sigma)")
                yield Input(value="3", id="cutoff_radius")

            with Horizontal(classes="row"):
                yield Button("Run", id="run_btn", variant="success")
                yield Button("Stop", id="stop_btn", variant="error")

                yield Label("")
                yield Label("Step 0/0", id="step_label")

            with Horizontal(classes="row"):
                yield Button("Plot:", id="plot", variant="primary")
                yield Select(options=self.enum_to_select_options(plots), id="plot_type")

            yield Log(id="output_log")

    def on_button_pressed(self, event: Button.Pressed) -> None:
        """Handle run and plotting actions.

        Parameters
        ----------
        event : Button.Pressed
            The button pressed event to handle."""

        if event.button.id == "run_btn":
            event.button.disabled = True  # prevent clicking twice
            self.run_sim()

        elif event.button.id == "stop_btn":
            if self.gas is not None:
                self.gas.abort = True

        elif event.button.id == "plot":
            plot_type = self.query_one(
                "#plot_type", Select
            ).value  # check correct plot type from list

            # run plotting on new thread.
            t = threading.Thread(target=self.plot, args=(plot_type,))
            t.start()

    def run_sim(self):
        """Run the simulation. Parse n_steps, store_microstates and then start sim_loop in new thread."""

        log = self.query_one("#output_log", Log)
        log.write_line("Starting simulation...")

        n_steps, store_microstates, *simulation_parameters = self.parse_ui()
        self.gas = vdwg.VanDerWaalsGas(*simulation_parameters)

        t = threading.Thread(target=self.sim_loop, args=(n_steps, store_microstates))
        t.start()

    def sim_loop(self, n_steps: int, store_microstates: bool):
        """The main simulation loop. Manages gas and writing to disk.

        Parameters
        ----------
        n_steps : int
            The number of steps to run.

        store_microstates : bool
            Should the microstates (positions, velocities) of every step be stored?"""

        # create variables referencing UI
        step_label = self.query_one("#step_label", Label)
        log = self.query_one("#output_log", Log)
        run_button = self.query_one("#run_btn", Button)

        # Open output file for writing
        with VdwWriter(self.output_file, self.gas, n_steps, store_microstates) as gw:
            for i in range(n_steps):
                # abort if gas.abort = True
                if self.gas.abort:
                    break

                # update step label
                self.app.call_from_thread(step_label.update, f"Step {i + 1}/{n_steps}")

                # step the gas and write to disk
                self.gas.step()
                gw.write_step()

                # print any messages in queue to log
                while len(self.gas.message_queue) > 0:
                    msg = self.gas.message_queue.pop(0)

                    if msg is not None:
                        self.app.call_from_thread(log.write_line, msg)

        # Re enable the run button. (disabled before sim_loop call)
        run_button.disabled = False
        self.app.call_from_thread(log.write_line, "Complete!")

    def parse_ui(self):
        """Collect all parameters from the UI.

        Returns
        -------
        parameters : tuple[int,bool,int,float,float,list[float],str,bool,float]
            (n_steps, store_microstates, n_particles, step_size_s,
            temp_kelvin, bounds_m, gas_name, is_ideal_gas,
            cutoff_dist_sigma)"""

        n_steps = int(self.query_one("#n_steps", Input).value)
        store_microstates = bool(self.query_one("#store_microstates", Checkbox).value)

        n_particles = int(self.query_one("#n_particles", Input).value)
        step_size_s = float(self.query_one("#step_size_fs", Input).value) * 1e-15
        temp_kelvin = float(self.query_one("#temperature", Input).value)

        # convert all nm -> m
        bounds_m = [
            float(self.query_one("#box_x", Input).value) * 1e-9,
            float(self.query_one("#box_y", Input).value) * 1e-9,
            float(self.query_one("#box_z", Input).value) * 1e-9,
        ]

        gas_name = self.query_one("#gas_type", Select).value
        is_ideal_gas = bool(self.query_one("#ideal_gas", Checkbox).value)
        cutoff_dist_sigma = float(self.query_one("#cutoff_radius", Input).value)

        # return all parameters as a tuple
        return (
            n_steps,
            store_microstates,
            n_particles,
            step_size_s,
            temp_kelvin,
            bounds_m,
            gas_name,
            is_ideal_gas,
            cutoff_dist_sigma,
        )

    def plot(self, plot_type: str):
        """Plot data from the simulation.

        Parameters
        ----------
        plot_type : str
            The value of the plot type from the enum plot_types in gas_plotting.py"""

        log = self.query_one("#output_log", Log)
        messages = []

        # the file chosen for the singular plots
        output_files = [
            os.path.join(self.output_folder, i)
            for i in os.listdir(self.output_folder)
            if i.endswith(".h5")
        ]

        if len(output_files) == 0:
            self.app.call_from_thread(
                log.write_line, "Cannot plot. Empty output directory."
            )
            return

        plot_file = output_files[0]

        # Trajectories
        if plot_type == "T":
            self.app.call_from_thread(log.write_line, "Plotting Gas....")

            messages.append(
                gp.plot_gas(
                    plot_file,
                    os.path.join(self.output_folder, "ParticleTrajectories.pdf"),
                )
            )
            messages.append("Plotted Trajectories.")

        # Pressure
        elif plot_type == "P":
            self.app.call_from_thread(log.write_line, "Plotting Gas Pressure....")
            messages.append(
                gp.plot_moving_average_pressure(
                    plot_file,
                    100,
                    os.path.join(self.output_folder, "PressureSeriesAvg.pdf"),
                )
            )
            messages.append("Plotted Pressure")

            messages.append(
                gp.plot_pressure(
                    plot_file, os.path.join(self.output_folder, "PressureSeries.pdf")
                )
            )
            messages.append("Plotted Pressure (moving average).")

            # Energy
        elif plot_type == "E":
            self.app.call_from_thread(log.write_line, "Plotting Gas Energy....")
            messages.append(
                gp.plot_total_energy(
                    plot_file,
                    os.path.join(self.output_folder, "TotalE.pdf"),
                )
            )
            messages.append("Plotted Energy")

            # Speeds
        elif plot_type == "S":
            self.app.call_from_thread(log.write_line, "Plotting Gas Speeds....")
            messages.append(
                gp.plot_gas_speeds(
                    plot_file, os.path.join(self.output_folder, "GasSpeeds.pdf"), 100
                )
            )
            messages.append("Plotted Speeds")

        elif plot_type == "PV":
            self.app.call_from_thread(log.write_line, "Plotting PV Diagram....")
            gp.plot_pv_diagram(
                output_files, os.path.join(self.output_folder, "PV_Diagram.pdf")
            )
            messages.append("Plotted PV diagram")

        elif plot_type == "PT":
            self.app.call_from_thread(log.write_line, "Plotting PT Diagram....")
            gp.plot_pt_diagram(
                output_files, os.path.join(self.output_folder, "PT_Diagram.pdf")
            )
            messages.append("Plotted PT diagram")

        self.safe_write_messages(messages)

    def safe_write_messages(self, messages: list[str]):
        """Write all messages to log. Thread safe.

        Parameters
        ----------
        messages : list[str]
            The messages to write."""
        log = self.query_one("#output_log", Log)

        while len(messages) > 0:
            msg = messages.pop(0)

            if msg is not None:
                self.app.call_from_thread(log.write_line, msg)


if __name__ == "__main__":
    app = GasSim()
    app.run()
