"""Generate per-method alignment figures based on cal_pose_error alignment data."""
import argparse
from pathlib import Path
from typing import Dict, Tuple, List

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401 Imports required for 3D projection

from cal_pose_error import (
    DEFAULT_EST_ROOT,
    DEFAULT_GT_PATH,
    DEFAULT_METHODS,
    DEFAULT_RECONSTRUCTION_SUBDIR,
    METHOD_ALIASES,
    METHOD_RECON_SUBDIR_OVERRIDES,
    _collect_gt_for_image_folder,
    compute_pose_alignment,
    read_colmap_images,
)

BLUE_RED_GREEN = LinearSegmentedColormap.from_list(
    "blue_green_red",
    ["#0000ff", "#00ff00", "#ff0000"],
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Plot per-method alignment trajectories with error colormap.")
    parser.add_argument("--gt", type=Path, default=DEFAULT_GT_PATH, help="Ground-truth COLMAP images.txt path")
    parser.add_argument("--est-root", type=Path, default=DEFAULT_EST_ROOT, help="Root directory containing method sub-folders")
    parser.add_argument(
        "--methods",
        nargs="+",
        default=None,
        help="Subset of default methods to plot. Defaults to all DEFAULT_METHODS.",
    )
    parser.add_argument("--recon-subdir", type=Path, default=DEFAULT_RECONSTRUCTION_SUBDIR, help="Reconstruction subdirectory")
    parser.add_argument("--dpi", type=int, default=200, help="Figure DPI used when saving.")
    return parser.parse_args()


def _set_axes_equal(ax: Axes3D, points: np.ndarray) -> None:
    if points.size == 0:
        return
    x, y, z = points
    max_range = np.array([x.max() - x.min(), y.max() - y.min(), z.max() - z.min()]).max()
    mid_x = (x.max() + x.min()) * 0.5
    mid_y = (y.max() + y.min()) * 0.5
    mid_z = (z.max() + z.min()) * 0.5
    ax.set_xlim(mid_x - max_range / 2, mid_x + max_range / 2)
    ax.set_ylim(mid_y - max_range / 2, mid_y + max_range / 2)
    ax.set_zlim(mid_z - max_range / 2, mid_z + max_range / 2)


def _ensure_output_dir(method_dir: Path) -> None:
    method_dir.mkdir(parents=True, exist_ok=True)


def _collect_method_data(
    methods: List[str],
    gt_images: Dict[str, Tuple[np.ndarray, np.ndarray]],
    est_root: Path,
    recon_subdir: Path,
) -> List[Dict]:
    collected: List[Dict] = []
    for method in methods:
        method_dir = est_root / method
        method_subdir = METHOD_RECON_SUBDIR_OVERRIDES.get(method, recon_subdir)
        recon_dir = method_dir / method_subdir
        images_path = recon_dir / "images.txt"
        if not images_path.exists():
            print(f"Skipping {method}: {images_path} not found")
            continue
        est_images = read_colmap_images(str(images_path))
        if len(gt_images) == 0 or len(est_images) == 0:
            print(f"Skipping {method}: missing GT or estimate poses")
            continue
        if len(est_images) < 3:
            print(f"Skipping {method}: only {len(est_images)} estimated poses found")
            continue
        results = compute_pose_alignment(gt_images, est_images)
        metrics, gt_points, est_points_aligned, _, _, trans_errors, _, _ = results
        collected.append(
            {
                "method": method,
                "method_dir": method_dir,
                "est_points_aligned": est_points_aligned,
                "trans_errors": trans_errors,
            }
        )
    return collected


def plot_method(
    method: str,
    data: Dict,
    dataset_gt_points: np.ndarray,
    vmin: float,
    vmax: float,
    dpi: int,
 ) -> None:
    method_dir = data["method_dir"]
    est_points_aligned = data["est_points_aligned"]
    trans_errors = data["trans_errors"]

    fig = plt.figure(figsize=(6, 6))
    ax = fig.add_subplot(111, projection="3d")

    if dataset_gt_points.size:
        ax.plot(*dataset_gt_points, linestyle="--", color="#808080", linewidth=1, label="GT path")
    sc = ax.scatter(
        est_points_aligned[0],
        est_points_aligned[1],
        est_points_aligned[2],
        c=trans_errors,
        cmap=BLUE_RED_GREEN,
        vmin=vmin,
        vmax=vmax,
        s=18,
        edgecolor="k",
        linewidth=0.2,
    )
    cbar = fig.colorbar(sc, ax=ax, pad=0.1, fraction=0.05)
    cbar.set_label("Translation error (m)")

    # ax.set_title(f"{METHOD_ALIASES.get(method, method)}")
    ax.set_xlabel("x (m)")
    ax.set_ylabel("y (m)")
    ax.set_zlabel("z (m)")
    combined_points = est_points_aligned
    if dataset_gt_points.size:
        combined_points = np.concatenate((combined_points, dataset_gt_points), axis=1)
    _set_axes_equal(ax, combined_points)
    ax.view_init(elev=30, azim=-60)
    ax.grid(False)

    _ensure_output_dir(method_dir)
    out_path = method_dir / "alignment_error.png"
    fig.tight_layout()
    fig.savefig(out_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out_path}")


def main() -> None:
    args = parse_args()
    gt_images = read_colmap_images(str(args.gt))
    dataset_gt_points, _ = _collect_gt_for_image_folder(
        args.est_root,
        args.est_root / "images",
        gt_images,
    )
    methods = args.methods or DEFAULT_METHODS
    method_data = _collect_method_data(methods, gt_images, args.est_root, args.recon_subdir)
    if not method_data:
        print("No methods with valid poses found; nothing to plot.")
        return
    vmax = max((data["trans_errors"].max() for data in method_data if data["trans_errors"].size), default=0.0)
    vmax = max(vmax, 1e-3)
    vmax = 0.15
    for data in method_data:
        plot_method(data["method"], data, dataset_gt_points, 0.0, vmax, args.dpi)


if __name__ == "__main__":
    main()
