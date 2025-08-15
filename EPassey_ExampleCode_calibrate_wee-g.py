"""
Script for calibrating tilt test data for Wee-g.

:author: Libby Passey

"""

import pathlib
import tomllib

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from tilt_calibration import (
    calibrate_Wee_g,
    fit_parabola,
    parabola,
    tilt_increment_means,
)


def _write_calibration_file(calibration_results: dict, filename: pathlib.Path) -> None:
    """Utility function for writing calibration results to file."""

    keys = calibration_results.keys()
    with filename.open("w") as f:
        print(",".join(keys), file=f)
        print(",".join([f"{calibration_results[key]:.3f}" for key in keys]), file=f)


def main(config: dict):
    input_file = (
        pathlib.Path(config["file"]["input_path"]) / config["file"]["input_filename"]
    )

    raw_data = pd.read_table(input_file, sep="\t", skipinitialspace=True)
    # Convert time form unix ms to datetime format
    raw_data["TIME"] = pd.to_datetime(
        raw_data["TIME"], origin="unix", unit="ms", utc=True
    )

    fig_raw, axes_raw = plt.subplots(
        nrows=2, ncols=1, figsize=(9, 6), constrained_layout=True
    )
    fig_parabolas, axes_parabolas = plt.subplots(
        nrows=2, ncols=1, figsize=(9, 6), constrained_layout=True
    )

    calibration_results = {}
    for i, axis in enumerate(["x", "z"]):
        measurement_ids = config["Measurement"][f"{axis}ID"]
        data = raw_data[raw_data["MEASUREMENTID"].isin(measurement_ids)]

        # Plot up raw data figure
        ax = axes_raw[i]
        ax.plot(data["TIME"], data["CH3R"])
        ax.set_ylabel("MEMS (V)")
        ax.grid(True)

        means = tilt_increment_means(data, ["CH3R", f"SCL3300_angle_{axis.upper()}"])

        optimal_fit_parameters, _ = fit_parabola(
            means[f"SCL3300_angle_{axis.upper()}"], means["CH3R"]
        )

        # Plot estimated gravity model parabola figure
        ax = axes_parabolas[i]
        parabola_x = np.arange(
            means[f"SCL3300_angle_{axis.upper()}"].min(),
            means[f"SCL3300_angle_{axis.upper()}"].max() + 0.01,
            0.01,
        )
        parabola_y = parabola(parabola_x, *optimal_fit_parameters)
        ax.plot(parabola_x, parabola_y, label="Parabola fit")
        ax.scatter(
            means[f"SCL3300_angle_{axis.upper()}"], means["CH3R"], label="Measurements"
        )
        ax.set(xlabel="Tilt (deg)", ylabel="MEMS (V)")
        ax.title.set_text(f"{axis} axis")
        ax.grid(True)

        # Calibration section
        null, voltage_min, _, calibration = calibrate_Wee_g(
            optimal_fit_parameters,
            means[f"SCL3300_angle_{axis.upper()}"],
            means["CH3R"],
        )

        print(
            f"Minimum MEMS (CH3R) output from {axis}-axis calibration is:\n"
            f"\t{voltage_min:.3f} V at {null:.3f} degrees.\n"
            f"The sensor calibration coefficient from {axis}-axis is:\n\t{calibration:.3f} Gal / V."
        )

        calibration_results[f"{axis}_null"] = null
        calibration_results[f"{axis}_voltage_min"] = voltage_min
        calibration_results[f"{axis}_calibration"] = calibration

    handles, labels = axes_parabolas[0].get_legend_handles_labels()
    fig_parabolas.legend(handles, labels, loc="upper left")

    # Write out figures
    figure_filepath = pathlib.Path(config["file"]["output_path"])
    filename_stem = config["file"]["output_filename"]
    fig_raw.savefig(figure_filepath / f"{filename_stem}_Raw.png")
    fig_parabolas.savefig(figure_filepath / f"{filename_stem}_Parabolas.png")

    # Write out calibration results
    calibration_outfile = pathlib.Path(config["file"]["calibration_output"])
    while True:
        if calibration_outfile.exists():
            overwrite = str(
                input("Config file exists, would you like to overwrite? (y)es/(n)o: ")
            )
            if overwrite == "yes" or overwrite == "y":
                _write_calibration_file(calibration_results, calibration_outfile)
            elif overwrite == "no" or overwrite == "n":
                print("Calibration result file not overwritten.")
            else:
                print("Not a valid input.")
                continue
        else:
            _write_calibration_file(calibration_results, calibration_outfile)
        break


if __name__ == "__main__":
    with open("WeegTiltConfig_12122022.toml", "rb") as fb:
        config = tomllib.load(fb)

    main(config)
