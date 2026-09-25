import numpy as np
import pandas as pd
import unittest

from mechanical_analysis.indentation import fit_hertz, hertz_force
from mechanical_analysis.column_detection import detect_columns, detect_unit
from mechanical_analysis.flexion import (
    ThreePointBendingGeometry,
    flexural_curve_from_force_displacement,
    flexural_properties,
    tukey_by_combined_group,
    two_way_anova,
    weibull_analysis,
)
from mechanical_analysis.readers import read_file
from mechanical_analysis.stress_strain import (
    Geometry,
    fit_young_modulus,
    mechanical_properties,
    select_elastic_region_by_stress_fraction,
    stress_strain_from_columns,
)


class MechanicalModelTests(unittest.TestCase):
    def test_stress_strain_from_force_displacement(self):
        raw = pd.DataFrame({"force": [0.0, 10.0], "disp": [0.0, 1.0]})
        data = stress_strain_from_columns(
            raw,
            force_col="force",
            displacement_col="disp",
            geometry=Geometry(area_mm2=5.0, initial_length_mm=10.0),
        )
        self.assertTrue(np.isclose(data.loc[1, "stress_mpa"], 2.0))
        self.assertTrue(np.isclose(data.loc[1, "strain"], 0.1))

    def test_stress_strain_preserves_invalid_rows_for_cleaning(self):
        raw = pd.DataFrame({"stress": [1.0, None], "strain": [0.1, 0.2]})
        data = stress_strain_from_columns(raw, stress_col="stress", strain_col="strain")
        self.assertEqual(len(data), 2)
        self.assertTrue(data["stress_mpa"].isna().iloc[1])

    def test_young_modulus_fit(self):
        strain = np.linspace(0, 0.1, 50)
        stress = 1000 * strain
        data = pd.DataFrame({"strain": strain, "stress_mpa": stress})
        region = select_elastic_region_by_stress_fraction(data, 0.1, 0.4)
        fit = fit_young_modulus(data, region)
        props = mechanical_properties(data, fit)
        self.assertTrue(np.isclose(props["young_modulus_mpa"], 1000.0))
        self.assertTrue(np.isclose(props["young_fit_r2"], 1.0))

    def test_hertz_fit_recovers_modulus(self):
        radius = 0.012
        er = 2500.0
        depth = np.linspace(0.001, 0.02, 50)
        force = hertz_force(depth, er, radius)
        fit = fit_hertz(depth, force, radius, max_depth_mm=0.025)
        self.assertTrue(np.isclose(fit["reduced_modulus_mpa"], er))
        self.assertTrue(np.isclose(fit["r2"], 1.0))

    def test_unit_detection_prefers_specific_units(self):
        self.assertEqual(detect_unit("Ch:Strain (mm/mm)"), "mm/mm")

    def test_position_maps_to_depth_for_microindentation(self):
        df = pd.DataFrame(columns=["Position (z), mm", "Fz, gf"])
        matches = detect_columns(df, experiment_type="microindentation")
        mapping = {match.original: match.variable for match in matches}
        self.assertEqual(mapping["Position (z), mm"], "depth")

    def test_mach_txt_reader(self):
        tables = read_file("Industrial_Z1/Ind_Vieja_21_1.txt")
        self.assertGreaterEqual(len(tables), 1)
        self.assertIn("Position", tables[0].data.columns)

    def test_flexural_curve_from_force_displacement(self):
        raw = pd.DataFrame({"force": [0.0, 10.0], "disp": [0.0, 1.0]})
        geometry = ThreePointBendingGeometry(span_mm=20.0, width_mm=5.0, thickness_mm=2.0)
        curve = flexural_curve_from_force_displacement(raw, "force", "disp", geometry)
        self.assertTrue(np.isclose(curve.loc[1, "flexural_stress_mpa"], 15.0))
        self.assertTrue(np.isclose(curve.loc[1, "flexural_strain"], 0.03))

    def test_flexural_properties(self):
        strain = np.linspace(0, 0.1, 50)
        stress = 500 * strain
        curve = pd.DataFrame({"flexural_strain": strain, "flexural_stress_mpa": stress})
        props = flexural_properties(curve)
        self.assertTrue(np.isclose(props["flexural_modulus_mpa"], 500.0))
        self.assertTrue(np.isclose(props["flexural_fit_r2"], 1.0))

    def test_flexion_factorial_and_tukey(self):
        df = pd.DataFrame(
            {
                "value": [1, 2, 2, 3, 5, 6, 6, 7],
                "type": ["A", "A", "B", "B", "A", "A", "B", "B"],
                "orientation": ["0", "0", "0", "0", "90", "90", "90", "90"],
            }
        )
        anova = two_way_anova(df, "value", "type", "orientation")
        tukey = tukey_by_combined_group(df, "value", ["type", "orientation"])
        self.assertIn("PR(>F)", anova.columns)
        self.assertGreaterEqual(len(tukey), 1)

    def test_weibull_analysis(self):
        table, summary = weibull_analysis([3.0, 5.0, 7.0, 9.0])
        self.assertEqual(len(table), 4)
        self.assertGreater(summary["weibull_modulus"], 0)


if __name__ == "__main__":
    unittest.main()
