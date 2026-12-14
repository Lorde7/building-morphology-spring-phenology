"""City-scale SEM for Figure 3b. Fit ten paths in five equations and report eight coefficients.

    python mechanism_sem.py --input city_means.csv --workdir results

The revised analysis uses one row per city. Shade, Received, DSR, DayLST
and ST must be averaged over the same eligible pixels within a city.
BMSI and Wind retain their citywide values. Cities have equal weight.
Supply the revised city table separately. The older input in sem_archive
represents a different sample and cannot reproduce the revised coefficients.

For --input, install semopy==2.3.11, pandas and numpy. The --archive
interface runs the same path specification in R/lavaan on archived data.
Both interfaces write only figure3b_paths.csv (standardized coefficients).
"""

import argparse
from pathlib import Path
import shutil
import subprocess


MODEL = """\
Wind ~ BMSI
Shade ~ BMSI
Received ~ Shade + DSR
DayLST ~ Received + Wind
ST ~ t*DayLST + g*Received + k*Wind + h*BMSI
BMSI ~~ DSR
Shade ~~ DSR
Wind ~~ DSR
Wind ~~ Shade
ST ~~ sr*ST
"""

# The direct effects of Received and Wind on ST remain in the joint fit.
FIGURE_PATHS = [
    ("BMSI", "Wind"),
    ("BMSI", "Shade"),
    ("Shade", "Received"),
    ("DSR", "Received"),
    ("Received", "DayLST"),
    ("Wind", "DayLST"),
    ("DayLST", "ST"),
    ("BMSI", "ST"),
]


def fit_figure_paths(source):
    import numpy as np
    import pandas as pd
    from semopy import Model

    variables = ["Shade", "Received", "DSR", "DayLST", "ST", "Wind", "BMSI"]
    cities = pd.read_csv(source, usecols=["city_id", *variables])
    if cities["city_id"].isna().any() or not cities["city_id"].is_unique:
        raise ValueError("Expected one row per city with a unique city_id.")
    x = cities[variables].astype(float)
    if not np.isfinite(x.to_numpy()).all():
        raise ValueError("All seven variables must be finite.")
    sd = x.std(ddof=0)
    if not (sd > 0).all():
        raise ValueError("Each variable must have positive variance.")
    z = (x - x.mean()) / sd
    if np.linalg.matrix_rank(z) < len(variables):
        raise ValueError("The city variables are linearly dependent.")

    # Initialize the ST equation by least squares, then re-estimate all
    # paths jointly by maximum likelihood.
    predictors = z[["DayLST", "Received", "Wind", "BMSI"]]
    beta = np.linalg.lstsq(predictors, z["ST"], rcond=None)[0]
    variance = np.mean((z["ST"] - predictors @ beta) ** 2)
    starts = "\n".join(
        f"START({value:.17g}) {label}"
        for label, value in zip(("t", "g", "k", "h", "sr"), [*beta, variance])
    )
    model = Model(MODEL + starts)
    result = model.fit(z, obj="MLW", solver="SLSQP",
                       options={"ftol": 1e-12, "maxiter": 10000})
    if not result.success or not np.isfinite(result.fun):
        raise RuntimeError(f"SEM fit failed: {result.message}")

    estimates = model.inspect(std_est=True, information=None)
    paths = estimates.loc[estimates["op"] == "~"].set_index(["rval", "lval"])
    expected = set(FIGURE_PATHS) | {("Received", "ST"), ("Wind", "ST")}
    if not paths.index.is_unique or set(paths.index) != expected:
        raise RuntimeError("The fitted paths do not match the ten specified regressions.")
    coefficients = paths.loc[FIGURE_PATHS, "Est. Std"].astype(float)
    if not np.isfinite(coefficients).all():
        raise RuntimeError("Non-finite standardized coefficient.")
    return coefficients.rename_axis(["From", "To"]).reset_index(name="Standardized beta")


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--workdir", type=Path, required=True)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--input", type=Path, help="Shared-pixel city_means.csv")
    mode.add_argument("--archive", type=Path, help="Legacy input directory for R/lavaan")
    parser.add_argument("--rscript", default="Rscript", help="Rscript for --archive")
    args = parser.parse_args()
    output = args.workdir / "figure3b_paths.csv"
    if output.exists():
        parser.error(f"{output} already exists. Choose another output directory.")

    if args.archive is not None:
        executable = shutil.which(args.rscript)
        if executable is None or not args.archive.is_dir():
            parser.error("Supply an existing archive and an Rscript executable.")
        script = Path(__file__).with_name("mechanism_sem_original.R")
        return subprocess.call([executable, str(script), str(args.workdir.resolve()),
                                str(args.archive.resolve())])

    if not args.input.is_file():
        parser.error("Supply the shared-pixel city_means.csv file.")
    try:
        paths = fit_figure_paths(args.input)
    except ImportError as exc:
        parser.error(f"{exc}. Install semopy==2.3.11 and its dependencies.")
    except ValueError as exc:
        parser.error(str(exc))

    args.workdir.mkdir(parents=True, exist_ok=True)
    paths.to_csv(output, mode="x", index=False)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
