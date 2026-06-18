#!/usr/bin/env python3
"""Plot AthenaK Ito tracer validation outputs.

The diagnostics mirror the paper's validation themes:

- square-pulse gas/tracer profiles and residuals,
- turbulence column maps and tracer/gas ratios,
- turbulence joint gas/tracer histograms,
- log10 tracer/gas ratio PDFs,
- density power spectra and tracer/gas power ratios.
"""

import argparse
import os
from pathlib import Path
import sys

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mplconfig")
os.environ.setdefault("XDG_CACHE_HOME", "/tmp")

import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
import numpy as np

sys.path.insert(0, "/home/rm3395/analysis_athena")
from athena_research.core.io_utils import read_binary


CASES = {
    "classical": {
        "square": "square_classical",
        "square_hi": "square_hi_classical",
        "turb": "turb_classical",
        "turb64_iso": "turb64_iso_classical",
        "turb128": "turb128_classical",
        "label": "Classical",
        "color": "#3b6fb6",
    },
    "ito": {
        "square": "square_ito",
        "square_hi": "square_hi_ito",
        "turb": "turb_ito",
        "turb64_iso": "turb64_iso_ito",
        "turb128": "turb128_ito",
        "label": "Ito-2",
        "color": "#111111",
    },
    "lagrangian_mc": {
        "square": "square_lagrangian_mc",
        "square_hi": "square_hi_lagrangian_mc",
        "turb": "turb_lagrangian_mc",
        "turb64_iso": "turb64_iso_lagrangian_mc",
        "turb128": "turb128_lagrangian_mc",
        "label": "MC",
        "color": "#b33c2e",
    },
}


def latest_file(directory, suffix):
    files = sorted(Path(directory).glob(f"*{suffix}"))
    return files[-1] if files else None


def case_files(root, case_name):
    run_dir = Path(root) / "runs" / case_name
    grid_file = latest_file(run_dir / "bin", ".bin")
    particle_file = latest_file(run_dir / "pbin", ".prtclbin")
    return run_dir, grid_file, particle_file


def read_particle_positions_binary(filename):
    """Read only particle positions from an AthenaK .prtclbin file."""
    filename = Path(filename)
    with filename.open("rb") as stream:
        header_int = np.fromfile(stream, dtype=np.int64, count=5)
        if len(header_int) != 5:
            raise ValueError(f"{filename} is too short to be a particle binary")

        magic_number, nparticles, nrdata, nidata, ngriddata = header_int
        if magic_number != 43:
            raise ValueError(
                f"Invalid particle magic number {magic_number}, expected 43"
            )

        header_real = np.fromfile(stream, dtype=np.float64, count=3)
        time, dt, ncycle_real = header_real

        var_names = []
        for _ in range(int(ngriddata)):
            var_names.append(stream.read(16).decode("utf-8").rstrip("\x00"))

        positions = {}
        for index, name in enumerate(("x", "y", "z")):
            if index >= nrdata:
                raise ValueError(f"{filename} has nrdata={nrdata}, need x/y/z")
            positions[name] = np.fromfile(stream, dtype=np.float64, count=nparticles)

        # Skip velocities, integer data, and grid data. The plots only need x/y/z.
        remaining_real_arrays = int(nrdata) - 3
        if remaining_real_arrays > 0:
            stream.seek(remaining_real_arrays * int(nparticles) * 8, os.SEEK_CUR)
        stream.seek(int(nidata) * int(nparticles) * 4, os.SEEK_CUR)
        stream.seek(int(ngriddata) * int(nparticles) * 8, os.SEEK_CUR)

    return {
        "time": float(time),
        "dt": float(dt),
        "ncycle": int(ncycle_real),
        "nparticles": int(nparticles),
        "nrdata": int(nrdata),
        "nidata": int(nidata),
        "ngriddata": int(ngriddata),
        "var_names": var_names,
        **positions,
    }


def load_case(root, case_name):
    run_dir, grid_file, particle_file = case_files(root, case_name)
    if grid_file is None or particle_file is None:
        return None
    return {
        "run_dir": run_dir,
        "grid_file": grid_file,
        "particle_file": particle_file,
        "grid": read_binary(str(grid_file)),
        "particles": read_particle_positions_binary(particle_file),
    }


def load_suite(root, family):
    loaded = {}
    for key, spec in CASES.items():
        case = load_case(root, spec[family])
        if case is not None:
            loaded[key] = case
    return loaded


def complete_suite_exists(root, family):
    for spec in CASES.values():
        _, grid_file, particle_file = case_files(root, spec[family])
        if grid_file is None or particle_file is None:
            return False
    return True


def select_turbulence_family(root, requested):
    if requested != "auto":
        return requested
    if complete_suite_exists(root, "turb128"):
        return "turb128"
    if complete_suite_exists(root, "turb64_iso"):
        return "turb64_iso"
    return "turb"


def select_square_family(root, requested):
    if requested != "auto":
        return requested
    if complete_suite_exists(root, "square_hi"):
        return "square_hi"
    return "square"


def normalize_mean(values):
    values = np.asarray(values, dtype=float)
    mean = np.nanmean(values)
    if not np.isfinite(mean) or mean == 0.0:
        return np.zeros_like(values, dtype=float)
    return values / mean


def _block_start(raw_start, block_size, global_size):
    if global_size <= block_size:
        return 0
    return min(max(int(raw_start), 0), global_size - block_size)


def get_grid_array(grid, var="dens"):
    """Assemble a uniform-mesh array with shape (Nx3, Nx2, Nx1)."""
    blocks = grid["mb_data"][var]
    shape = (grid["Nx3"], grid["Nx2"], grid["Nx1"])
    if len(blocks) == 1 and np.asarray(blocks[0]).shape == shape:
        return np.asarray(blocks[0], dtype=float)

    full = np.full(shape, np.nan, dtype=float)
    mb_logical = grid.get("mb_logical")
    for block_index, (block, mb_index) in enumerate(zip(blocks, grid["mb_index"])):
        block = np.asarray(block, dtype=float)
        nz, ny, nx = block.shape
        if mb_logical is not None:
            logical = np.asarray(mb_logical[block_index], dtype=int)
            i0 = logical[0] * nx
            j0 = logical[1] * ny
            k0 = logical[2] * nz
        else:
            i0 = _block_start(mb_index[0], nx, grid["Nx1"])
            j0 = _block_start(mb_index[2], ny, grid["Nx2"])
            k0 = _block_start(mb_index[4], nz, grid["Nx3"])

        i1 = min(i0 + nx, grid["Nx1"])
        j1 = min(j0 + ny, grid["Nx2"])
        k1 = min(k0 + nz, grid["Nx3"])
        full[k0:k1, j0:j1, i0:i1] = block[: k1 - k0, : j1 - j0, : i1 - i0]

    if np.isnan(full).any():
        missing = np.count_nonzero(np.isnan(full))
        raise ValueError(f"Could not assemble full {var} grid; {missing} cells missing")
    return full


def grid_centers(grid, axis):
    n = grid[f"Nx{axis}"]
    xmin = grid[f"x{axis}min"]
    xmax = grid[f"x{axis}max"]
    dx = (xmax - xmin) / n
    return xmin + (np.arange(n) + 0.5) * dx


def wrap_positions(values, xmin, xmax):
    span = xmax - xmin
    return ((values - xmin) % span) + xmin


def tracer_profile_x(particles, grid, gas_mean):
    edges = np.linspace(grid["x1min"], grid["x1max"], grid["Nx1"] + 1)
    x = wrap_positions(particles["x"], grid["x1min"], grid["x1max"])
    counts, _ = np.histogram(x, bins=edges)
    return normalize_mean(counts) * gas_mean


def plot_square(root, outdir, family):
    loaded = load_suite(root, family)
    if not loaded:
        return None

    reference = next(iter(loaded.values()))
    grid = reference["grid"]
    x = grid_centers(grid, 1)
    gas = get_grid_array(grid, "dens").mean(axis=(0, 1))
    gas_mean = gas.mean()

    fig, axes = plt.subplots(
        2,
        1,
        figsize=(8.0, 7.0),
        sharex=True,
        gridspec_kw={"height_ratios": [2.0, 1.0]},
    )
    axes[0].plot(x, gas, color="#d8a020", lw=2.5, label="Gas")

    for key, case in loaded.items():
        spec = CASES[key]
        tracer = tracer_profile_x(case["particles"], case["grid"], gas_mean)
        axes[0].step(
            x, tracer, where="mid", color=spec["color"], lw=1.7, label=spec["label"]
        )
        axes[1].step(
            x,
            (tracer - gas) / np.maximum(gas, 1.0e-30),
            where="mid",
            color=spec["color"],
            lw=1.4,
            label=spec["label"],
        )

    axes[0].set_ylabel("Density")
    axes[1].set_ylabel("(tracer - gas) / gas")
    axes[1].set_xlabel("x")
    axes[1].axhline(0.0, color="0.55", lw=0.9)
    axes[0].legend(loc="upper right", ncol=2, frameon=False)
    axes[0].set_title(
        f"{family} tracer comparison, t = {reference['grid']['time']:.5g}"
    )
    axes[0].set_xlim(grid["x1min"], grid["x1max"])
    axes[0].grid(alpha=0.18)
    axes[1].grid(alpha=0.18)
    fig.tight_layout()

    if family == "square":
        outpath = Path(outdir) / "square_wave_tracer_density_comparison.png"
    else:
        outpath = Path(outdir) / f"{family}_tracer_density_comparison.png"
    fig.savefig(outpath, dpi=180)
    plt.close(fig)
    return outpath


def particle_column_xy(particles, grid):
    xedges = np.linspace(grid["x1min"], grid["x1max"], grid["Nx1"] + 1)
    yedges = np.linspace(grid["x2min"], grid["x2max"], grid["Nx2"] + 1)
    x = wrap_positions(particles["x"], grid["x1min"], grid["x1max"])
    y = wrap_positions(particles["y"], grid["x2min"], grid["x2max"])
    counts, _, _ = np.histogram2d(y, x, bins=(yedges, xedges))
    return normalize_mean(counts)


def particle_density_grid(particles, grid):
    xedges = np.linspace(grid["x1min"], grid["x1max"], grid["Nx1"] + 1)
    yedges = np.linspace(grid["x2min"], grid["x2max"], grid["Nx2"] + 1)
    zedges = np.linspace(grid["x3min"], grid["x3max"], grid["Nx3"] + 1)
    x = wrap_positions(particles["x"], grid["x1min"], grid["x1max"])
    y = wrap_positions(particles["y"], grid["x2min"], grid["x2max"])
    z = wrap_positions(particles["z"], grid["x3min"], grid["x3max"])
    counts, _ = np.histogramdd((z, y, x), bins=(zedges, yedges, xedges))
    return normalize_mean(counts)


def gas_column_xy(grid):
    return normalize_mean(get_grid_array(grid, "dens").sum(axis=0))


def gas_density_grid(grid):
    return normalize_mean(get_grid_array(grid, "dens"))


def finite_log10(values):
    return np.log10(np.maximum(np.asarray(values, dtype=float), 1.0e-30))


def common_image_limits(arrays, low=1.0, high=99.0):
    joined = np.concatenate([np.ravel(values) for values in arrays])
    joined = joined[np.isfinite(joined)]
    if joined.size == 0:
        return 0.0, 1.0
    vmin, vmax = np.nanpercentile(joined, [low, high])
    if not np.isfinite(vmin) or not np.isfinite(vmax) or vmin == vmax:
        center = np.nanmean(joined)
        if not np.isfinite(center):
            return 0.0, 1.0
        pad = max(0.1 * abs(center), 0.1)
        return center - pad, center + pad
    return vmin, vmax


def plot_turbulence_columns(loaded, outdir, family):
    reference = next(iter(loaded.values()))
    ref_grid = reference["grid"]
    gas_cols = {key: gas_column_xy(case["grid"]) for key, case in loaded.items()}
    tracer_cols = {
        key: particle_column_xy(case["particles"], case["grid"])
        for key, case in loaded.items()
    }

    image_vmin, image_vmax = common_image_limits(
        [*gas_cols.values(), *tracer_cols.values()], 1.0, 99.0
    )

    ratios = {
        key: tracer_cols[key] / np.maximum(gas_cols[key], 1.0e-30)
        for key in loaded
    }
    ratio_vmin, ratio_vmax = common_image_limits(ratios.values(), 2.0, 98.0)
    ratio_span = max(abs(ratio_vmin - 1.0), abs(ratio_vmax - 1.0), 0.1)
    ratio_vmin = max(0.0, 1.0 - ratio_span)
    ratio_vmax = 1.0 + ratio_span

    ncols = len(loaded) + 1
    fig, axes = plt.subplots(
        2, ncols, figsize=(3.1 * ncols, 6.0), constrained_layout=True
    )
    extent = [ref_grid["x1min"], ref_grid["x1max"], ref_grid["x2min"], ref_grid["x2max"]]

    im0 = axes[0, 0].imshow(
        gas_cols[next(iter(loaded))],
        origin="lower",
        extent=extent,
        cmap="magma",
        vmin=image_vmin,
        vmax=image_vmax,
    )
    axes[0, 0].set_title("Gas column")
    axes[1, 0].axis("off")

    im_ratio = None
    for col, (key, case) in enumerate(loaded.items(), start=1):
        spec = CASES[key]
        axes[0, col].imshow(
            tracer_cols[key],
            origin="lower",
            extent=extent,
            cmap="magma",
            vmin=image_vmin,
            vmax=image_vmax,
        )
        axes[0, col].set_title(f"{spec['label']} tracer")
        im_ratio = axes[1, col].imshow(
            ratios[key],
            origin="lower",
            extent=extent,
            cmap="coolwarm",
            vmin=ratio_vmin,
            vmax=ratio_vmax,
        )
        axes[1, col].set_title("tracer / gas")

    for ax in axes.ravel():
        ax.set_xticks([])
        ax.set_yticks([])
    fig.colorbar(im0, ax=axes[0, :], shrink=0.75, label="normalized column")
    if im_ratio is not None:
        fig.colorbar(im_ratio, ax=axes[1, 1:], shrink=0.75, label="ratio")
    fig.suptitle(
        f"{family} tracer columns, t = {reference['grid']['time']:.5g}"
    )

    outpath = Path(outdir) / f"{family}_tracer_column_comparison.png"
    fig.savefig(outpath, dpi=180)
    plt.close(fig)
    return outpath


def plot_turbulence_joint_histograms(loaded, outdir, family):
    ncols = len(loaded)
    fig, axes = plt.subplots(
        1, ncols, figsize=(3.6 * ncols, 3.5), constrained_layout=True
    )
    if ncols == 1:
        axes = [axes]

    logs = {}
    for key, case in loaded.items():
        gas_col = gas_column_xy(case["grid"])
        tracer_col = particle_column_xy(case["particles"], case["grid"])
        logs[key] = (finite_log10(gas_col), finite_log10(tracer_col))
    limits = common_image_limits([item for pair in logs.values() for item in pair], 0.5, 99.5)
    lo, hi = limits

    last_hist = None
    for ax, (key, (xlog, ylog)) in zip(axes, logs.items()):
        spec = CASES[key]
        hist = ax.hist2d(
            xlog.ravel(),
            ylog.ravel(),
            bins=80,
            range=[[lo, hi], [lo, hi]],
            norm=LogNorm(),
            cmap="viridis",
        )
        last_hist = hist
        ax.plot([lo, hi], [lo, hi], color="0.75", lw=1.0)
        ax.set_title(spec["label"])
        ax.set_xlabel("log10 gas column")
        ax.set_ylabel("log10 tracer column")

    if last_hist is not None:
        fig.colorbar(last_hist[3], ax=axes, shrink=0.75, label="pixels")
    fig.suptitle(f"{family} joint gas/tracer column histograms")

    outpath = Path(outdir) / f"{family}_joint_density_histograms.png"
    fig.savefig(outpath, dpi=180)
    plt.close(fig)
    return outpath


def plot_turbulence_ratio_pdf(loaded, outdir, family):
    fig, ax = plt.subplots(figsize=(7.0, 4.5))
    all_values = []
    values_by_case = {}
    for key, case in loaded.items():
        gas_col = gas_column_xy(case["grid"])
        tracer_col = particle_column_xy(case["particles"], case["grid"])
        values = finite_log10(tracer_col / np.maximum(gas_col, 1.0e-30)).ravel()
        values = values[np.isfinite(values)]
        values_by_case[key] = values
        all_values.append(values)

    joined = np.concatenate(all_values)
    lo, hi = np.nanpercentile(joined, [0.5, 99.5])
    width = max(abs(lo), abs(hi), 0.05)
    bins = np.linspace(-width, width, 80)

    for key, values in values_by_case.items():
        spec = CASES[key]
        mu = np.mean(values)
        sigma = np.std(values)
        ax.hist(
            values,
            bins=bins,
            density=True,
            histtype="step",
            lw=1.8,
            color=spec["color"],
            label=f"{spec['label']}: mu={mu:.3g}, sigma={sigma:.3g}",
        )

    ax.axvline(0.0, color="0.55", lw=0.9)
    ax.set_xlabel("log10 tracer/gas column")
    ax.set_ylabel("PDF")
    ax.set_title(f"{family} tracer/gas column-ratio PDFs")
    ax.legend(frameon=False)
    ax.grid(alpha=0.18)
    fig.tight_layout()

    outpath = Path(outdir) / f"{family}_log_density_ratio_pdf.png"
    fig.savefig(outpath, dpi=180)
    plt.close(fig)
    return outpath


def radial_power_spectrum(field):
    field = np.asarray(field, dtype=float)
    field = field - np.mean(field)
    nz, ny, nx = field.shape
    fft = np.fft.rfftn(field)
    power = np.abs(fft) ** 2 / field.size**2

    kz = np.fft.fftfreq(nz) * nz
    ky = np.fft.fftfreq(ny) * ny
    kx = np.fft.rfftfreq(nx) * nx
    kkz, kky, kkx = np.meshgrid(kz, ky, kx, indexing="ij")
    kmag = np.sqrt(kkx**2 + kky**2 + kkz**2)

    bins = np.arange(0.5, np.max(kmag) + 1.5, 1.0)
    which = np.digitize(kmag.ravel(), bins) - 1
    valid = (which >= 0) & (which < len(bins) - 1)
    counts = np.bincount(which[valid], minlength=len(bins) - 1)
    psum = np.bincount(
        which[valid], weights=power.ravel()[valid], minlength=len(bins) - 1
    )
    mask = counts > 0
    k = 0.5 * (bins[:-1] + bins[1:])
    return k[mask], psum[mask] / counts[mask]


def plot_turbulence_spectra(loaded, outdir, family):
    reference = next(iter(loaded.values()))
    kgas, pgas = radial_power_spectrum(gas_density_grid(reference["grid"]))
    pgas_plot = np.maximum(pgas, 1.0e-300)

    spectra = {}
    for key, case in loaded.items():
        spectra[key] = radial_power_spectrum(
            particle_density_grid(case["particles"], case["grid"])
        )

    fig, axes = plt.subplots(
        2,
        1,
        figsize=(7.0, 7.0),
        sharex=True,
        gridspec_kw={"height_ratios": [2.0, 1.0]},
    )
    axes[0].loglog(kgas, pgas_plot, color="#d8a020", lw=2.2, label="Gas")
    for key, (k, power) in spectra.items():
        spec = CASES[key]
        axes[0].loglog(
            k, np.maximum(power, 1.0e-300), color=spec["color"], lw=1.7,
            label=spec["label"]
        )
        shared = min(len(power), len(pgas))
        axes[1].semilogx(
            k[:shared],
            (power[:shared] - pgas[:shared]) / np.maximum(pgas[:shared], 1.0e-300),
            color=spec["color"],
            lw=1.5,
            label=spec["label"],
        )

    axes[1].axhline(0.0, color="0.55", lw=0.9)
    axes[0].set_ylabel("Power")
    axes[1].set_ylabel("(tracer - gas) / gas")
    axes[1].set_xlabel("k")
    axes[0].set_title(f"{family} density power spectra")
    axes[0].legend(frameon=False, ncol=2)
    axes[0].grid(alpha=0.18, which="both")
    axes[1].grid(alpha=0.18, which="both")
    fig.tight_layout()

    outpath = Path(outdir) / f"{family}_density_power_spectra.png"
    fig.savefig(outpath, dpi=180)
    plt.close(fig)
    return outpath


def plot_turbulence_suite(root, outdir, family, make_spectra=True):
    loaded = load_suite(root, family)
    loaded = {key: val for key, val in loaded.items() if val is not None}
    if not loaded:
        return []

    made = [
        plot_turbulence_columns(loaded, outdir, family),
        plot_turbulence_joint_histograms(loaded, outdir, family),
        plot_turbulence_ratio_pdf(loaded, outdir, family),
    ]
    if make_spectra:
        made.append(plot_turbulence_spectra(loaded, outdir, family))
    return made


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--root",
        default="/scratch/gpfs/QUATAERT/rmohapatra/ito_tracers_test",
        help="Scratch test root containing runs/ and plots/.",
    )
    parser.add_argument("--outdir", default=None)
    parser.add_argument(
        "--square-family",
        choices=("auto", "square", "square_hi"),
        default="auto",
        help="Use low-stat square outputs, high-stat square outputs, or auto-select.",
    )
    parser.add_argument(
        "--turb-family",
        choices=("auto", "turb", "turb64_iso", "turb128"),
        default="auto",
        help="Use smoke turbulence outputs, 128^3 turbulence outputs, or auto-select.",
    )
    parser.add_argument(
        "--skip-spectra",
        action="store_true",
        help="Skip the 3D particle deposition and power-spectrum diagnostic.",
    )
    parser.add_argument(
        "--skip-square",
        action="store_true",
        help="Skip the square-wave comparison and only generate turbulence plots.",
    )
    args = parser.parse_args()

    outdir = Path(args.outdir) if args.outdir else Path(args.root) / "plots"
    outdir.mkdir(parents=True, exist_ok=True)

    made = []
    square_family = None
    if not args.skip_square:
        square_family = select_square_family(args.root, args.square_family)
        square_path = plot_square(args.root, outdir, square_family)
        if square_path is not None:
            made.append(square_path)

    turbulence_family = select_turbulence_family(args.root, args.turb_family)
    made.extend(
        plot_turbulence_suite(
            args.root,
            outdir,
            turbulence_family,
            make_spectra=not args.skip_spectra,
        )
    )

    if made:
        if square_family is not None:
            print(f"Using square family: {square_family}")
        print(f"Using turbulence family: {turbulence_family}")
        print("Wrote plots:")
        for path in made:
            print(path)
    else:
        print("No plots written; no complete case outputs found.")


if __name__ == "__main__":
    main()
