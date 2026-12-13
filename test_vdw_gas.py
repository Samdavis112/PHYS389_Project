import unittest
import os

import numpy as np
from scipy.constants import Boltzmann as kB

from vdw_gas import VanDerWaalsGas


class TestVDWGasMethods(unittest.TestCase):
    def test_bad_initalisation(self):
        """Tests that the class can detect wrong input parameters"""

        # Test for negative particle count
        with self.assertRaises(ValueError):
            gas = VanDerWaalsGas(-1, 1.0)

        # Test for negative step size
        with self.assertRaises(ValueError):
            gas = VanDerWaalsGas(1, -1.0)

        # Test for negative temperature
        with self.assertRaises(ValueError):
            gas = VanDerWaalsGas(1, 1.0, -300)

        # Test for negative bounds
        with self.assertRaises(ValueError):
            gas = VanDerWaalsGas(1, 1.0, bounds=np.array([-1.0, -1.0, -1.0]))

        # Test for invalid gas name
        with self.assertRaises(ValueError):
            gas = VanDerWaalsGas(1, 1.0, gas_name="CO2")

        # Test for negative cutoff distance
        with self.assertRaises(ValueError):
            gas = VanDerWaalsGas(1, 1.0, cutoff_distance_sigma=-1.0)

    def test_get_inital_positions(self):
        """Tests that the get inital positions method correctly spaces the particles"""

        # put n particles in a 1m3 box. => per_side = (n)^1/3 => avg distance = 1/per_side
        n = 10000

        positions = VanDerWaalsGas.get_inital_positions(np.array([1.0, 1.0, 1.0]), n)
        min_distance = 0.9 * 1 / (n ** (1 / 3))  # 90% of avg distance

        # calculate displacements. shape (n, n, 3)
        disp = positions[:, np.newaxis, :] - positions[np.newaxis, :, :]

        # compute squared distances
        dist_sq = np.sum(disp**2, axis=2)

        # ignore i=j by setting diagonal to infinity
        np.fill_diagonal(dist_sq, np.inf)

        # Check if any squared distance is smaller than d_min^2
        smallest_dist = np.sqrt(np.min(dist_sq))
        self.assertTrue(
            smallest_dist > min_distance,
            f"Smallest distance ({smallest_dist}m) is smaller than \
                90% of avg_distance ({min_distance}m)!",
        )

    def test_generate_velocities(self):
        """Compare generated velocities to characteristic speeds derived from the M.B. distribution.
        Tests v_avg to within 1%  over n=10000 to n=10000"""

        # 10000 to 100000 proton mass particles at 300K
        for n in range(10000, 100000, 5000):
            T = 300
            m = 1.67e-27
            vels = VanDerWaalsGas.generate_velocites(T, n, m)
            speeds = np.linalg.norm(vels, axis=1)

            v_avg = np.sqrt(8 * kB * T / (np.pi * m))

            # avg
            avg = np.mean(speeds)
            self.assertAlmostEqual(
                avg,
                v_avg,
                delta=0.01 * v_avg,
                msg=f"Mean speed ({avg}m/s) not equal to characteristic mean speed ({v_avg}m/s).",
            )

    def test_ideal_gas_pressure(self):
        """Check average ideal gas pressure against simulation. Checked within 1%"""
        T = 1000.0
        n = 10000
        n_steps = 10000
        step = 1e-10
        length = 1e-6
        bounds = [length, length, length]
        gas_param_file = os.path.join(os.path.dirname(__file__), "gas_parameters.csv")

        gas = VanDerWaalsGas(
            n, step, T, bounds, is_ideal_gas=True, gas_param_file=gas_param_file
        )
        pressure = []

        for _ in range(n_steps):
            gas.step()
            pressure.append(gas.pressure)

        avg_pressure = np.mean(
            pressure[int(n / 15) :]
        )  # cutoff first 15% of steps to allow thermalisation
        ig_pressure = gas.ideal_gas_law_pressure()

        self.assertAlmostEqual(
            avg_pressure,
            ig_pressure,
            delta=0.01 * ig_pressure,
            msg=f"Pressure ({avg_pressure}pa) is not equal to ideal gas law pressure ({ig_pressure})!",
        )

    def test_vdw_gas_pressure(self):
        """Check average ideal gas pressure against simulation. Checked within 3%"""
        T = 1000.0
        n = 500
        n_steps = 10000
        step = 1e-15
        length = 1e-8
        bounds = [length, length, length]
        gas_param_file = os.path.join(os.path.dirname(__file__), "gas_parameters.csv")

        gas = VanDerWaalsGas(n, step, T, bounds, gas_param_file=gas_param_file)
        pressure = []

        for _ in range(n_steps):
            gas.step()
            pressure.append(gas.pressure)

        avg_pressure = np.mean(
            pressure[int(n / 15) :]
        )  # cutoff first 15% of steps to allow thermalisation
        vdw_pressure = gas.van_der_waals_pressure()

        self.assertAlmostEqual(
            avg_pressure,
            vdw_pressure,
            delta=0.03 * vdw_pressure,
            msg=f"Pressure ({avg_pressure}pa) is not equal to vdw gas law pressure ({vdw_pressure})!",
        )


if __name__ == "__main__":
    unittest.main(verbosity=2)
