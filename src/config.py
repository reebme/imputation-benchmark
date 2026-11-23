"""Project paths shared by notebooks."""

from pathlib import Path

ROOT_FOLDER = Path(__file__).resolve().parents[1]
PLOT_FOLDER = ROOT_FOLDER / "results" / "plots"
SYNTHETIC_DATA_FOLDER = ROOT_FOLDER / "data" / "synthetic"
AR_PLOT_FOLDER = ROOT_FOLDER / "results" / "ar_plots"
