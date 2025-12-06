#!/usr/bin/env python3
"""Compute reprojection error from a COLMAP reconstruction."""
from __future__ import annotations

import argparse
import math
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compute pixel reprojection errors from COLMAP outputs.")
    parser.add_argument(
        "reconstruction_dir",
        type=Path,
        nargs="?",
        default=Path(
            "data_test/tum_360_less/results_superpoint+lightglue_matching_lowres_quality_high_camera_configured/reconstruction/0"
        ),
        help="Directory containing cameras.txt, images.txt, points3D.txt",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Limit the number of images processed (useful for quick checks)",
    )
    return parser.parse_args()


def qvec2rotmat(qvec: np.ndarray) -> np.ndarray:
    q0, q1, q2, q3 = qvec
    return np.array(
        [
            [1 - 2 * (q2**2 + q3**2), 2 * (q1 * q2 - q0 * q3), 2 * (q1 * q3 + q0 * q2)],
            [2 * (q1 * q2 + q0 * q3), 1 - 2 * (q1**2 + q3**2), 2 * (q2 * q3 - q0 * q1)],
            [2 * (q1 * q3 - q0 * q2), 2 * (q2 * q3 + q0 * q1), 1 - 2 * (q1**2 + q2**2)],
        ]
    )


def read_cameras(path: Path) -> Dict[int, Dict[str, np.ndarray]]:
    cameras = {}
    with path.open() as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            elems = line.split()
            cam_id = int(elems[0])
            model = elems[1]
            width = int(elems[2])
            height = int(elems[3])
            params = np.array(list(map(float, elems[4:])))
            cameras[cam_id] = {
                "model": model,
                "width": width,
                "height": height,
                "params": params,
            }
    if not cameras:
        raise RuntimeError(f"No cameras found in {path}")
    return cameras


def read_points3d(path: Path) -> Dict[int, np.ndarray]:
    points = {}
    with path.open() as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            elems = line.split()
            point_id = int(elems[0])
            xyz = np.array(list(map(float, elems[1:4])))
            points[point_id] = xyz
    if not points:
        raise RuntimeError(f"No 3D points found in {path}")
    return points


def read_images(path: Path) -> List[Dict]:
    images = []
    with path.open() as f:
        while True:
            header = f.readline()
            if not header:
                break
            header = header.strip()
            if not header or header.startswith("#"):
                continue
            elems = header.split()
            image_id = int(elems[0])
            qvec = np.array(list(map(float, elems[1:5])))
            tvec = np.array(list(map(float, elems[5:8])))
            cam_id = int(elems[8])
            name = elems[9]
            points_line = f.readline().strip()
            xy_ids = points_line.split()
            points2d = []
            for i in range(0, len(xy_ids), 3):
                x = float(xy_ids[i])
                y = float(xy_ids[i + 1])
                point_id = int(xy_ids[i + 2])
                points2d.append((x, y, point_id))
            images.append(
                {
                    "image_id": image_id,
                    "qvec": qvec,
                    "tvec": tvec,
                    "camera_id": cam_id,
                    "name": name,
                    "points2d": points2d,
                }
            )
    if not images:
        raise RuntimeError(f"No images found in {path}")
    return images


# Camera model helpers -------------------------------------------------------


def apply_radial(x: float, y: float, k: Tuple[float, ...]) -> Tuple[float, float]:
    r2 = x * x + y * y
    radial = 1.0
    r_pow = r2
    for coeff in k:
        radial += coeff * r_pow
        r_pow *= r2
    return x * radial, y * radial


def apply_tangential(x: float, y: float, p1: float, p2: float) -> Tuple[float, float]:
    r2 = x * x + y * y
    x_t = x + 2 * p1 * x * y + p2 * (r2 + 2 * x * x)
    y_t = y + p1 * (r2 + 2 * y * y) + 2 * p2 * x * y
    return x_t, y_t


def project_point(camera: Dict, xyz_cam: np.ndarray) -> Tuple[float, float]:
    if xyz_cam[2] <= 0:
        raise ValueError("Point behind camera")
    x = xyz_cam[0] / xyz_cam[2]
    y = xyz_cam[1] / xyz_cam[2]

    model = camera["model"].upper()
    params = camera["params"]

    if model == "SIMPLE_PINHOLE":
        f, cx, cy = params
        x_d, y_d = x, y
        u = f * x_d + cx
        v = f * y_d + cy
    elif model == "PINHOLE":
        fx, fy, cx, cy = params
        x_d, y_d = x, y
        u = fx * x_d + cx
        v = fy * y_d + cy
    elif model == "SIMPLE_RADIAL":
        f, cx, cy, k1 = params
        x_d, y_d = apply_radial(x, y, (k1,))
        u = f * x_d + cx
        v = f * y_d + cy
    elif model == "RADIAL":
        f, cx, cy, k1, k2 = params
        x_d, y_d = apply_radial(x, y, (k1, k2))
        u = f * x_d + cx
        v = f * y_d + cy
    elif model == "OPENCV":
        fx, fy, cx, cy, k1, k2, p1, p2, k3 = params
        x_r, y_r = apply_radial(x, y, (k1, k2, k3))
        x_t, y_t = apply_tangential(x_r, y_r, p1, p2)
        u = fx * x_t + cx
        v = fy * y_t + cy
    else:
        raise NotImplementedError(f"Camera model {model} not supported")

    return u, v


# Main computation -----------------------------------------------------------


def compute_errors(cameras: Dict, images: List[Dict], points3d: Dict) -> List[float]:
    errors: List[float] = []
    for image in images:
        R = qvec2rotmat(image["qvec"]).astype(float)
        t = image["tvec"].astype(float)
        cam = cameras[image["camera_id"]]
        for x_obs, y_obs, pid in image["points2d"]:
            if pid == -1 or pid not in points3d:
                continue
            xyz = points3d[pid]
            xyz_cam = R @ xyz + t
            if xyz_cam[2] <= 0:
                continue
            try:
                u, v = project_point(cam, xyz_cam)
            except NotImplementedError:
                raise
            except Exception:
                continue
            err = math.hypot(u - x_obs, v - y_obs)
            errors.append(err)
    return errors


def main() -> None:
    args = parse_args()
    recon_dir = args.reconstruction_dir
    cameras_path = recon_dir / "cameras.txt"
    images_path = recon_dir / "images.txt"
    points_path = recon_dir / "points3D.txt"

    cameras = read_cameras(cameras_path)
    images = read_images(images_path)
    points3d = read_points3d(points_path)

    if args.limit is not None:
        images = images[: args.limit]

    errors = compute_errors(cameras, images, points3d)

    if not errors:
        print("No valid observations found.")
        return

    errors_np = np.array(errors)
    rmse = math.sqrt(float(np.mean(errors_np**2)))
    print(f"Observations: {len(errors)}")
    print(f"RMSE: {rmse:.4f} px")
    print(f"Mean: {np.mean(errors_np):.4f} px")
    print(f"Median: {np.median(errors_np):.4f} px")
    print(f"Min/Max: {np.min(errors_np):.4f} / {np.max(errors_np):.4f} px")


if __name__ == "__main__":
    main()
