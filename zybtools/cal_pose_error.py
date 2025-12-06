import math
import json
import argparse
import re
from pathlib import Path
from typing import Dict, List, Tuple, Optional

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation as SciRotation

try:
    from openpyxl import Workbook  # type: ignore
except ImportError:  # pragma: no cover - optional dependency
    Workbook = None

DEFAULT_GT_PATH = Path("gsicp_data/tum/rgbd_dataset_freiburg1_360_colmap/sparse/gt/images.txt")
DEFAULT_EST_ROOT = Path("data_test/tum/tum_360_less")
DEFAULT_METHODS = [
    "results_superpoint+lightglue_matching_lowres_quality_high_camera_configured",
    "results_sift+kornia_matcher_matching_lowres_quality_high_camera_configured",
    "results_superpoint+kornia_matcher_matching_lowres_quality_high_camera_configured",
    "results_disk+lightglue_matching_lowres_quality_high_camera_configured",
    "results_orb+kornia_matcher_matching_lowres_quality_high_camera_configured",
    "colmap",
    "glomap",
]
METHOD_ALIASES = {
    "results_superpoint+lightglue_matching_lowres_quality_high_camera_configured": "sp+lg",
    "results_sift+kornia_matcher_matching_lowres_quality_high_camera_configured": "sift+bf",
    "results_superpoint+kornia_matcher_matching_lowres_quality_high_camera_configured": "sp+bf",
    "results_disk+lightglue_matching_lowres_quality_high_camera_configured": "disk+lg",
    "results_orb+kornia_matcher_matching_lowres_quality_high_camera_configured":"orb+bf",
    "colmap": "colmap",
    "glomap":"glomap",
}
METHOD_RECON_SUBDIR_OVERRIDES = {
    "colmap": Path("0"),
    "glomap": Path("0"),
}
DEFAULT_RECONSTRUCTION_SUBDIR = Path("reconstruction/0")
DEFAULT_EXCEL_NAME = "pose_reprojection_report.xlsx"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compute pose alignment errors against GT and aggregate reprojection error for multiple methods."
    )
    parser.add_argument("--gt", type=Path, default=DEFAULT_GT_PATH, help="Ground-truth COLMAP images.txt path")
    parser.add_argument(
        "--est-root",
        type=Path,
        default=DEFAULT_EST_ROOT,
        help="Root directory containing method sub-folders",
    )
    parser.add_argument(
        "--methods",
        nargs="+",
        default=None,
        help="List of method folder names to evaluate. If omitted, auto-detect",
    )
    parser.add_argument(
        "--recon-subdir",
        type=Path,
        default=DEFAULT_RECONSTRUCTION_SUBDIR,
        help="Relative reconstruction sub-directory (default: reconstruction/0)",
    )
    parser.add_argument(
        "--excel-name",
        type=str,
        default=DEFAULT_EXCEL_NAME,
        help="Output Excel filename (saved under est-root)",
    )
    parser.add_argument(
        "--skip-ply",
        action="store_true",
        help="Skip writing aligned pose PLY files",
    )
    return parser.parse_args()


def qvec2rotmat(qvec):
    return np.array([
        [1 - 2 * qvec[2]**2 - 2 * qvec[3]**2,
         2 * qvec[1] * qvec[2] - 2 * qvec[0] * qvec[3],
         2 * qvec[3] * qvec[1] + 2 * qvec[0] * qvec[2]],
        [2 * qvec[1] * qvec[2] + 2 * qvec[0] * qvec[3],
         1 - 2 * qvec[1]**2 - 2 * qvec[3]**2,
         2 * qvec[2] * qvec[3] - 2 * qvec[0] * qvec[1]],
        [2 * qvec[3] * qvec[1] - 2 * qvec[0] * qvec[2],
         2 * qvec[2] * qvec[3] + 2 * qvec[0] * qvec[1],
         1 - 2 * qvec[1]**2 - 2 * qvec[2]**2]])

def read_colmap_images(path):
    images = {}
    with open(path, "r") as f:
        while True:
            line = f.readline()
            if not line:
                break
                break
            line = line.strip()
            if len(line) == 0 or line[0] == "#":
                continue
            
            elems = line.split()
            # image_id = int(elems[0])
            qvec = np.array(list(map(float, elems[1:5])))
            tvec = np.array(list(map(float, elems[5:8])))
            # camera_id = int(elems[8])
            image_name = elems[9]
            
            # Calculate camera center
            R = qvec2rotmat(qvec)
            t = tvec
            center = -np.dot(R.T, t)
            
            # Store center and rotation (C2W)
            # Colmap stores R_wc (World to Camera), so we store R_wc.T = R_cw
            images[image_name] = (center, R.T)
            
            # Skip points line
            f.readline()
    return images

def umeyama_alignment(x, y, with_scale=True):
    """Solve Sim(3) alignment via nonlinear least squares instead of SVD."""
    if x.shape != y.shape:
        raise ValueError("Point sets must share the same shape")
    m, n = x.shape
    if m != 3:
        raise ValueError("Point sets must be 3xN")
    if n < 3:
        raise ValueError("Need at least 3 correspondences for alignment")

    mx = x.mean(axis=1)
    my = y.mean(axis=1)
    x_centered = x - mx[:, None]
    y_centered = y - my[:, None]

    def unpack_params(params):
        if with_scale:
            log_scale = params[0]
            scale = math.exp(log_scale)
            quat = params[1:5]
            trans = params[5:8]
        else:
            scale = 1.0
            quat = params[0:4]
            trans = params[4:7]
        quat_norm = np.linalg.norm(quat)
        if quat_norm == 0:
            quat = np.array([0.0, 0.0, 0.0, 1.0])
            quat_norm = 1.0
        rot = SciRotation.from_quat(quat / quat_norm)
        return scale, rot, trans

    def residuals(params):
        scale, rot, trans = unpack_params(params)
        transformed = scale * rot.apply(x.T).T + trans[:, None]
        return (y - transformed).ravel()

    log_scale0 = 0.0
    quat0 = np.array([0.0, 0.0, 0.0, 1.0])
    trans0 = my - mx
    if with_scale:
        init = np.concatenate(([log_scale0], quat0, trans0))
    else:
        init = np.concatenate((quat0, trans0))

    result = least_squares(residuals, init, method="lm")
    if not result.success:
        raise RuntimeError(f"Sim3 optimization failed: {result.message}")

    scale, rot, trans = unpack_params(result.x)
    return float(scale), rot.as_matrix(), trans

def save_poses_ply(path, gt_points, est_points):
    with open(path, 'w') as f:
        num_points = gt_points.shape[1] + est_points.shape[1]
        f.write("ply\n")
        f.write("format ascii 1.0\n")
        f.write(f"element vertex {num_points}\n")
        f.write("property float x\n")
        f.write("property float y\n")
        f.write("property float z\n")
        f.write("property uchar red\n")
        f.write("property uchar green\n")
        f.write("property uchar blue\n")
        f.write("end_header\n")

        # Write GT points (Blue)
        for i in range(gt_points.shape[1]):
            f.write(f"{gt_points[0, i]} {gt_points[1, i]} {gt_points[2, i]} 0 0 255\n")

        # Write Est points (Red)
        for i in range(est_points.shape[1]):
            f.write(f"{est_points[0, i]} {est_points[1, i]} {est_points[2, i]} 255 0 0\n")
    print(f"Saved aligned poses to {path}")


def _value_to_rgb(value: float, vmin: float, vmax: float) -> Tuple[int, int, int]:
    if vmax <= vmin:
        ratio = 0.0
    else:
        ratio = (value - vmin) / (vmax - vmin)
        ratio = max(0.0, min(1.0, ratio))
    if ratio < 0.5:
        # blue -> green
        t = ratio * 2
        start = np.array([0, 0, 255])
        end = np.array([0, 255, 0])
    else:
        # green -> red
        t = (ratio - 0.5) * 2
        start = np.array([0, 255, 0])
        end = np.array([255, 0, 0])
    color = start + (end - start) * t
    return tuple(int(c) for c in color)


def save_colored_point_cloud(
    path: Path,
    points: np.ndarray,
    errors: Optional[np.ndarray] = None,
    *,
    colors: Optional[np.ndarray] = None,
    vmin: float = 0.0,
    vmax: Optional[float] = None,
) -> None:
    if points.size == 0:
        print(f"Skipping colored point cloud: no points for {path}")
        return
    if errors is not None and errors.size == 0:
        print(f"Skipping colored point cloud: no errors for {path}")
        return
    if points.shape[0] == 3:
        coords = points
    elif points.shape[1] == 3:
        coords = points.T
    else:
        raise ValueError("Points must be shape (3, N) or (N, 3)")
    if colors is not None:
        color_values = colors
        if color_values.shape[0] == 3:
            color_values = color_values.T
        color_values = color_values.astype(np.int32)
    elif errors is not None:
        if vmax is None:
            vmax = float(np.max(errors))
        else:
            vmax = float(vmax)
        color_values = np.array([_value_to_rgb(value, vmin, vmax) for value in errors], dtype=np.int32)
    else:
        color_values = np.tile(np.array([255, 255, 255], dtype=np.int32), (coords.shape[1], 1))
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w') as f:
        f.write("ply\n")
        f.write("format ascii 1.0\n")
        f.write(f"element vertex {coords.shape[1]}\n")
        f.write("property float x\n")
        f.write("property float y\n")
        f.write("property float z\n")
        f.write("property uchar red\n")
        f.write("property uchar green\n")
        f.write("property uchar blue\n")
        f.write("end_header\n")
        for idx in range(coords.shape[1]):
            x, y, z = coords[:, idx]
            r, g, b = color_values[idx]
            f.write(f"{x} {y} {z} {r} {g} {b}\n")
    print(f"Saved colored point cloud to {path}")


def _apply_alignment(points: np.ndarray, scale: float, rotation: np.ndarray, translation: np.ndarray) -> np.ndarray:
    if points.size == 0:
        return points
    if points.shape[0] == 3:
        coords = points
    elif points.shape[1] == 3:
        coords = points.T
    else:
        raise ValueError("Points must be shape (3, N) or (N, 3)")
    aligned = scale * (rotation @ coords) + translation.reshape(3, 1)
    return aligned



def _camera_geometry(center: np.ndarray, rotation: np.ndarray, scale: float = 0.05) -> Tuple[np.ndarray, np.ndarray]:
    plane_depth = scale
    half_w = scale * 0.8
    half_h = scale * 0.6
    local_corners = np.array(
        [
            [-half_w, half_h, plane_depth],
            [half_w, half_h, plane_depth],
            [half_w, -half_h, plane_depth],
            [-half_w, -half_h, plane_depth],
        ],
        dtype=np.float32,
    )
    face_tris = [
        (0, 1, 2),
        (2, 3, 0),
    ]
    face_vertices: List[np.ndarray] = []
    edge_vertices: List[np.ndarray] = []
    center_world = center.astype(np.float32)
    for tri in face_tris:
        for idx in tri:
            world = rotation @ local_corners[idx] + center_world
            face_vertices.append(world)
    for corner in local_corners:
        world_corner = rotation @ corner + center_world
        edge_vertices.append(center_world)
        edge_vertices.append(world_corner)
    return np.asarray(face_vertices, dtype=np.float32), np.asarray(edge_vertices, dtype=np.float32)


def save_camera_glb(
    path: Path,
    camera_sets: List[Tuple[np.ndarray, List[np.ndarray], Tuple[float, float, float]]],
    scale: float = 0.05,
    point_clouds: Optional[List[Tuple[np.ndarray, Tuple[float, float, float]]]] = None,
) -> None:
    face_vertices: List[np.ndarray] = []
    face_colors: List[np.ndarray] = []
    edge_vertices: List[np.ndarray] = []
    edge_colors: List[np.ndarray] = []
    point_vertices: List[np.ndarray] = []
    point_colors: List[np.ndarray] = []

    def _rgba(rgb: np.ndarray, alpha: float = 1.0) -> np.ndarray:
        return np.array([rgb[0], rgb[1], rgb[2], alpha], dtype=np.float32)

    for centers, rotations, color in camera_sets:
        if centers.size == 0:
            continue
        base_rgb = np.array(color, dtype=np.float32)
        # Lighten the face color so camera planes appear pastel instead of black/dark.
        face_rgb = np.clip(0.5 + 0.5 * base_rgb, 0.0, 1.0)
        face_color_vec = _rgba(face_rgb)
        edge_color_vec = _rgba(base_rgb)
        for center, R in zip(centers.T, rotations):
            face, edges = _camera_geometry(center.astype(np.float32), R.astype(np.float32), scale)
            if face.size:
                face_vertices.append(face)
                face_colors.append(np.tile(face_color_vec, (face.shape[0], 1)))
            if edges.size:
                edge_vertices.append(edges)
                edge_colors.append(np.tile(edge_color_vec, (edges.shape[0], 1)))

    if point_clouds:
        for pts, color in point_clouds:
            if pts.size == 0:
                continue
            pts_arr = pts.astype(np.float32)
            if pts_arr.shape[0] == 3:
                pts_arr = pts_arr.T
            if pts_arr.shape[1] != 3:
                raise ValueError("Point cloud must have shape (N,3) or (3,N)")
            color_vec = np.array([*color, 1.0], dtype=np.float32)
            point_vertices.append(pts_arr)
            point_colors.append(np.tile(color_vec, (pts_arr.shape[0], 1)))

    if not (face_vertices or edge_vertices or point_vertices):
        print(f"No geometry to save for {path}")
        return

    def _stack(data_list: List[np.ndarray]) -> Optional[np.ndarray]:
        if not data_list:
            return None
        return np.vstack(data_list)

    face_pos = _stack(face_vertices)
    face_col = _stack(face_colors)
    edge_pos = _stack(edge_vertices)
    edge_col = _stack(edge_colors)
    point_pos = _stack(point_vertices)
    point_col = _stack(point_colors)

    buffer_views = []
    accessors = []
    meshes = []
    materials: List[Dict] = []
    nodes = []
    bin_data = bytearray()
    face_material_index: Optional[int] = None

    def _add_buffer_view(data_bytes: bytes) -> Tuple[int, int]:
        offset = len(bin_data)
        bin_data.extend(data_bytes)
        byte_length = len(data_bytes)
        padding = (4 - (len(bin_data) % 4)) % 4
        if padding:
            bin_data.extend(b'\x00' * padding)
        buffer_views.append({
            "buffer": 0,
            "byteOffset": offset,
            "byteLength": byte_length,
            "target": 34962,
        })
        return len(buffer_views) - 1, byte_length

    def _ensure_face_material() -> int:
        nonlocal face_material_index
        if face_material_index is None:
            face_material_index = len(materials)
            materials.append({"doubleSided": True})
        return face_material_index

    def _add_geometry(positions: np.ndarray, colors: np.ndarray, mode: int, material_idx: Optional[int] = None) -> None:
        if positions is None or colors is None:
            return
        pos_bytes = positions.astype(np.float32).tobytes()
        col_bytes = colors.astype(np.float32).tobytes()
        pos_view, _ = _add_buffer_view(pos_bytes)
        col_view, _ = _add_buffer_view(col_bytes)
        count = positions.shape[0]
        min_vals = positions.min(axis=0).tolist()
        max_vals = positions.max(axis=0).tolist()
        pos_accessor_index = len(accessors)
        accessors.append({
            "bufferView": pos_view,
            "componentType": 5126,
            "count": count,
            "type": "VEC3",
            "min": min_vals,
            "max": max_vals,
        })
        color_accessor_index = len(accessors)
        accessors.append({
            "bufferView": col_view,
            "componentType": 5126,
            "count": count,
            "type": "VEC4",
        })
        mesh_index = len(meshes)
        meshes.append({
            "primitives": [
                {
                    "attributes": {
                        "POSITION": pos_accessor_index,
                        "COLOR_0": color_accessor_index,
                    },
                    "mode": mode,
                    **({"material": material_idx} if material_idx is not None else {}),
                }
            ]
        })
        nodes.append({"mesh": mesh_index})

    if face_pos is not None:
        material_idx = _ensure_face_material()
        _add_geometry(face_pos, face_col, 4, material_idx)
    if edge_pos is not None:
        _add_geometry(edge_pos, edge_col, 1)
    if point_pos is not None:
        _add_geometry(point_pos, point_col, 0)

    gltf = {
        "asset": {"version": "2.0"},
        "buffers": [
            {
                "byteLength": len(bin_data),
            }
        ],
        "bufferViews": buffer_views,
        "accessors": accessors,
        "meshes": meshes,
        **({"materials": materials} if materials else {}),
        "nodes": nodes,
        "scenes": [
            {
                "nodes": list(range(len(nodes))),
            }
        ],
        "scene": 0,
    }

    json_chunk = json.dumps(gltf, separators=(',', ':')).encode('utf-8')
    json_padding = (4 - (len(json_chunk) % 4)) % 4
    json_chunk += b' ' * json_padding

    bin_chunk = bytes(bin_data)
    bin_padding = (4 - (len(bin_chunk) % 4)) % 4
    bin_chunk += b'\x00' * bin_padding

    total_length = 12 + 8 + len(json_chunk) + 8 + len(bin_chunk)

    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('wb') as f:
        f.write(b'glTF')
        f.write((2).to_bytes(4, 'little'))
        f.write(total_length.to_bytes(4, 'little'))

        f.write(len(json_chunk).to_bytes(4, 'little'))
        f.write((0x4E4F534A).to_bytes(4, 'little'))
        f.write(json_chunk)

        f.write(len(bin_chunk).to_bytes(4, 'little'))
        f.write((0x004E4942).to_bytes(4, 'little'))
        f.write(bin_chunk)

    print(f"Saved GLB to {path}")


def discover_methods(est_root: Path, recon_subdir: Path) -> List[str]:
    methods: List[str] = []
    if not est_root.is_dir():
        return methods
    for child in sorted(est_root.iterdir()):
        if not child.is_dir():
            continue
        images_path = child / recon_subdir / "images.txt"
        if images_path.exists():
            methods.append(child.name)
    return methods


def compute_pose_alignment(
    gt_images: Dict[str, Tuple[np.ndarray, np.ndarray]],
    est_images: Dict[str, Tuple[np.ndarray, np.ndarray]],
):
    common_images = sorted(list(set(gt_images.keys()) & set(est_images.keys())))
    if len(common_images) < 3:
        raise ValueError("Not enough common images for alignment (need >=3)")

    gt_points = []
    est_points = []
    gt_rotations = []
    est_rotations = []

    for name in common_images:
        gt_points.append(gt_images[name][0])
        gt_rotations.append(gt_images[name][1])
        est_points.append(est_images[name][0])
        est_rotations.append(est_images[name][1])

    gt_points = np.array(gt_points).T
    est_points = np.array(est_points).T

    s, R_align, t_align = umeyama_alignment(est_points, gt_points, with_scale=True)
    est_points_aligned = s * np.dot(R_align, est_points) + t_align.reshape(3, 1)

    trans_errors = np.linalg.norm(gt_points - est_points_aligned, axis=0)
    rot_errors = []
    aligned_rotations: List[np.ndarray] = []
    for R_gt, R_est in zip(gt_rotations, est_rotations):
        R_est_aligned = np.dot(R_align, R_est)
        aligned_rotations.append(R_est_aligned)
        R_diff = np.dot(R_est_aligned, R_gt.T)
        trace = np.trace(R_diff)
        trace = np.clip((trace - 1) / 2, -1.0, 1.0)
        angle = np.degrees(np.arccos(trace))
        rot_errors.append(angle)
    rot_errors = np.array(rot_errors)

    metrics = {
        "common_images": len(common_images),
        "scale": float(s),
        "translation_rmse": float(np.sqrt(np.mean(trans_errors**2))),
        "translation_mean": float(np.mean(trans_errors)),
        "translation_median": float(np.median(trans_errors)),
        "translation_min": float(np.min(trans_errors)),
        "translation_max": float(np.max(trans_errors)),
        "rotation_rmse": float(np.sqrt(np.mean(rot_errors**2))),
        "rotation_mean": float(np.mean(rot_errors)),
        "rotation_median": float(np.median(rot_errors)),
        "rotation_min": float(np.min(rot_errors)),
        "rotation_max": float(np.max(rot_errors)),
    }

    alignment = (s, R_align, t_align)
    return (
        metrics,
        gt_points,
        est_points_aligned,
        gt_rotations,
        aligned_rotations,
        trans_errors,
        rot_errors,
        alignment,
    )


def _collect_gt_for_image_folder(
    est_root: Path,
    image_dir: Path,
    gt_images: Dict[str, Tuple[np.ndarray, np.ndarray]],
):
    if not image_dir.exists():
        return np.zeros((3, 0), dtype=np.float32), []
    centers: List[np.ndarray] = []
    rotations: List[np.ndarray] = []
    key_to_path: Dict[str, Path] = {}
    for child in sorted(image_dir.rglob("*")):
        if not child.is_file():
            continue
        rel_to_root = child.relative_to(est_root).as_posix()
        rel_to_images = child.relative_to(image_dir).as_posix()
        for key in (rel_to_root, rel_to_images, child.name):
            if key not in key_to_path:
                key_to_path[key] = child
    seen_paths = set()
    def _numeric_key(name: str):
        stem = Path(name).stem
        match = re.search(r"\d+", stem)
        if match:
            return int(match.group())
        return stem.lower()

    for image_name, (center, rotation) in sorted(gt_images.items(), key=lambda pair: _numeric_key(pair[0])):
        path = key_to_path.get(image_name)
        if path is None:
            path = key_to_path.get(Path(image_name).name)
        if path is None or path in seen_paths:
            continue
        centers.append(center)
        rotations.append(rotation)
        seen_paths.add(path)
    if not centers:
        return np.zeros((3, 0), dtype=np.float32), []
    return np.array(centers, dtype=np.float32).T, rotations


def evaluate_method(
    method_name: str,
    gt_images: Dict[str, Tuple[np.ndarray, np.ndarray]],
    est_images_path: Path,
    recon_dir: Path,
    skip_ply: bool,
    dataset_gt_points: np.ndarray,
    dataset_gt_rotations: List[np.ndarray],
):
    est_images = read_colmap_images(str(est_images_path))
    if not est_images:
        raise RuntimeError(f"No poses found in {est_images_path}")

    metrics, gt_points, est_points_aligned, gt_rots, est_rots, trans_errors, _, alignment = compute_pose_alignment(gt_images, est_images)

    if not skip_ply:
        ply_path = recon_dir / f"aligned_poses_{method_name}.ply"
        save_poses_ply(str(ply_path), gt_points, est_points_aligned)

    point_clouds: List[Tuple[np.ndarray, Tuple[float, float, float]]] = []
    method_points_data = load_point_cloud(recon_dir / "points3D.txt")
    aligned_points = None
    method_colors = None
    if method_points_data is not None:
        method_points, method_colors = method_points_data
        s_align, R_align, t_align = alignment
        aligned_points = _apply_alignment(method_points, s_align, R_align, t_align)
        if aligned_points.size:
            point_clouds.append((aligned_points, (0.7, 0.7, 0.7)))

    camera_sets: List[Tuple[np.ndarray, List[np.ndarray], Tuple[float, float, float]]] = []
    if dataset_gt_points.size:
        camera_sets.append((dataset_gt_points, dataset_gt_rotations, (0.0, 1.0, 1.0)))
    camera_sets.append((gt_points, gt_rots, (0.0, 0.0, 1.0)))
    camera_sets.append((est_points_aligned, est_rots, (1.0, 0.0, 0.0)))
    save_camera_glb(
        recon_dir / f"poses_{method_name}.glb",
        camera_sets,
        point_clouds=point_clouds,
    )

    if aligned_points is not None and aligned_points.size:
        colored_path = recon_dir / f"aligned_points_{method_name}.ply"
        save_colored_point_cloud(colored_path, aligned_points, colors=method_colors)

    repro_stats = summarize_reprojection_error(recon_dir)
    metrics.update({
        "method": method_name,
        "reproj_count": 0,
        "reproj_rmse": float("nan"),
        "reproj_mean": float("nan"),
        "reproj_median": float("nan"),
        "reproj_min": float("nan"),
        "reproj_max": float("nan"),
    })
    if repro_stats is not None:
        metrics.update({
            "reproj_count": repro_stats["count"],
            "reproj_rmse": repro_stats["rmse"],
            "reproj_mean": repro_stats["mean"],
            "reproj_median": repro_stats["median"],
            "reproj_min": repro_stats["min"],
            "reproj_max": repro_stats["max"],
        })

    return metrics


def print_metrics(metrics: Dict[str, float]) -> None:
    print(f"Common images: {metrics['common_images']}")
    print(f"Scale: {metrics['scale']:.6f}")
    print("-" * 30)
    print("Translation Error (ATE):")
    print(f"RMSE: {metrics['translation_rmse']:.6f}")
    print(f"Mean: {metrics['translation_mean']:.6f}")
    print(f"Median: {metrics['translation_median']:.6f}")
    print(f"Min: {metrics['translation_min']:.6f}")
    print(f"Max: {metrics['translation_max']:.6f}")
    print("-" * 30)
    print("Rotation Error (degrees):")
    print(f"RMSE: {metrics['rotation_rmse']:.6f}")
    print(f"Mean: {metrics['rotation_mean']:.6f}")
    print(f"Median: {metrics['rotation_median']:.6f}")
    print(f"Min: {metrics['rotation_min']:.6f}")
    print(f"Max: {metrics['rotation_max']:.6f}")
    print("-" * 30)
    repro_rmse = metrics.get("reproj_rmse")
    if repro_rmse is not None and not math.isnan(repro_rmse):
        print("Reprojection Error (pixels):")
        print(f"Observations: {metrics['reproj_count']}")
        print(f"RMSE: {repro_rmse:.6f}")
        print(f"Mean: {metrics['reproj_mean']:.6f}")
        print(f"Median: {metrics['reproj_median']:.6f}")
        print(f"Min: {metrics['reproj_min']:.6f}")
        print(f"Max: {metrics['reproj_max']:.6f}")
        print("-" * 30)


def write_excel_report(results: List[Dict[str, float]], excel_path: Path) -> None:
    if Workbook is None:
        raise ImportError("openpyxl is required to write Excel files. Please install it via pip install openpyxl.")

    full_headers = [
        "translation_rmse",
        "translation_mean",
        "translation_max",
        "rotation_rmse",
        "rotation_mean",
        "rotation_max",
        "reproj_count",
        "reproj_mean",
    ]

    less_headers = [
        "translation_rmse",
        "translation_mean",
        "translation_max",
        "rotation_rmse",
        "rotation_mean",
        "rotation_max",
        "reproj_count",
        "reproj_mean",
    ]

    _write_transposed_excel(results, excel_path, full_headers, "pose_reprojection")
    less_path = excel_path.with_name(f"{excel_path.stem}_less{excel_path.suffix}")
    _write_transposed_excel(results, less_path, less_headers, "pose_reprojection_less")


def _write_transposed_excel(
    results: List[Dict[str, float]],
    excel_path: Path,
    headers: List[str],
    sheet_title: str,
) -> None:
    excel_path.parent.mkdir(parents=True, exist_ok=True)
    wb = Workbook()
    ws = wb.active
    ws.title = sheet_title

    def _cell_value(value):
        if isinstance(value, str) or value is None:
            return value
        try:
            return float(value)
        except (TypeError, ValueError):
            return value

    method_names = []
    for idx, res in enumerate(results, start=1):
        method_key = res.get("method", f"method_{idx}")
        display_name = METHOD_ALIASES.get(method_key, method_key)
        method_names.append(display_name)
    ws.append(["metric", *method_names])

    for metric in headers:
        row = [metric]
        for res in results:
            row.append(_cell_value(res.get(metric)))
        ws.append(row)

    wb.save(excel_path)

def main():
    args = parse_args()
    gt_path = args.gt
    est_root = args.est_root
    default_recon_subdir = args.recon_subdir

    if not gt_path.exists():
        print(f"GT path not found: {gt_path}")
        return
    if not est_root.exists():
        print(f"Est root not found: {est_root}")
        return

    methods = args.methods
    if methods is None:
        methods = []
        for method in DEFAULT_METHODS:
            method_recon_subdir = METHOD_RECON_SUBDIR_OVERRIDES.get(method, default_recon_subdir)
            if (est_root / method / method_recon_subdir / "images.txt").exists():
                methods.append(method)
        if not methods:
            methods = DEFAULT_METHODS

    print(f"Evaluating GT poses from {gt_path}")
    gt_images = read_colmap_images(str(gt_path))
    print(f"Found {len(gt_images)} GT poses.")

    dataset_gt_points, dataset_gt_rotations = _collect_gt_for_image_folder(
        est_root,
        est_root / "images",
        gt_images,
    )

    results = []
    for method in methods:
        method_dir = est_root / method
        method_recon_subdir = METHOD_RECON_SUBDIR_OVERRIDES.get(method, default_recon_subdir)
        recon_dir = method_dir / method_recon_subdir
        est_images_path = recon_dir / "images.txt"

        display_name = METHOD_ALIASES.get(method, method)
        print("=" * 50)
        print(f"Method: {display_name} ({method})")

        if not est_images_path.exists():
            print(f"images.txt not found: {est_images_path}")
            continue

        try:
            metrics = evaluate_method(
                method,
                gt_images,
                est_images_path,
                recon_dir,
                args.skip_ply,
                dataset_gt_points,
                dataset_gt_rotations,
            )
        except Exception as exc:
            print(f"[{method}] evaluation failed: {exc}")
            continue

        results.append(metrics)
        print_metrics(metrics)

    if not results:
        print("No successful evaluations.")
        return

    excel_path = est_root / args.excel_name
    try:
        write_excel_report(results, excel_path)
    except Exception as exc:
        print(f"Excel export skipped: {exc}")
    else:
        print(f"Saved Excel report to {excel_path}")


def read_cameras_file(path: Path) -> Dict[int, Dict[str, np.ndarray]]:
    cameras = {}
    with path.open() as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            elems = line.split()
            cam_id = int(elems[0])
            cameras[cam_id] = {
                "model": elems[1],
                "width": int(elems[2]),
                "height": int(elems[3]),
                "params": np.array(list(map(float, elems[4:])))
            }
    if not cameras:
        raise RuntimeError(f"No cameras found in {path}")
    return cameras


def read_points3d_file(path: Path) -> Dict[int, Tuple[np.ndarray, np.ndarray]]:
    points = {}
    with path.open() as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            elems = line.split()
            point_id = int(elems[0])
            coords = np.array(list(map(float, elems[1:4])), dtype=np.float32)
            color = np.array(list(map(int, elems[4:7])), dtype=np.uint8)
            points[point_id] = (coords, color)
    if not points:
        raise RuntimeError(f"No 3D points found in {path}")
    return points


def load_point_cloud(points_path: Path) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    if not points_path.exists():
        return None
    try:
        points = read_points3d_file(points_path)
    except RuntimeError:
        return None
    if not points:
        return None
    coords = np.stack([coords for coords, _ in points.values()], axis=0).astype(np.float32).T
    colors = np.stack([color for _, color in points.values()], axis=0)
    return coords, colors


def read_image_measurements(path: Path) -> List[Dict]:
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
                pid = int(xy_ids[i + 2])
                points2d.append((x, y, pid))
            images.append({
                "image_id": image_id,
                "qvec": qvec,
                "tvec": tvec,
                "camera_id": cam_id,
                "name": name,
                "points2d": points2d,
            })
    if not images:
        raise RuntimeError(f"No images found in {path}")
    return images


def apply_radial(x: float, y: float, coeffs: Tuple[float, ...]) -> Tuple[float, float]:
    r2 = x * x + y * y
    radial = 1.0
    r_pow = r2
    for c in coeffs:
        radial += c * r_pow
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
        u = f * x + cx
        v = f * y + cy
    elif model == "PINHOLE":
        fx, fy, cx, cy = params
        u = fx * x + cx
        v = fy * y + cy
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


def compute_reprojection_errors(
    cameras: Dict[int, Dict[str, np.ndarray]],
    images: List[Dict],
    points3d: Dict[int, Tuple[np.ndarray, np.ndarray]],
) -> List[float]:
    errors: List[float] = []
    for image in images:
        R = qvec2rotmat(image["qvec"]).astype(float)
        t = image["tvec"].astype(float)
        cam = cameras[image["camera_id"]]
        for x_obs, y_obs, pid in image["points2d"]:
            if pid == -1 or pid not in points3d:
                continue
            xyz_cam = R @ points3d[pid][0] + t
            if xyz_cam[2] <= 0:
                continue
            try:
                u, v = project_point(cam, xyz_cam)
            except Exception:
                continue
            errors.append(math.hypot(u - x_obs, v - y_obs))
    return errors


def summarize_reprojection_error(recon_dir: Path) -> Optional[Dict[str, float]]:
    cameras_path = recon_dir / "cameras.txt"
    images_path = recon_dir / "images.txt"
    points_path = recon_dir / "points3D.txt"

    for path in (cameras_path, images_path, points_path):
        if not path.exists():
            raise FileNotFoundError(f"Missing {path}")

    cameras = read_cameras_file(cameras_path)
    images = read_image_measurements(images_path)
    points3d = read_points3d_file(points_path)

    errors = compute_reprojection_errors(cameras, images, points3d)
    if not errors:
        return None

    errors_np = np.array(errors)
    rmse = math.sqrt(float(np.mean(errors_np**2)))
    return {
        "count": len(errors),
        "rmse": rmse,
        "mean": float(np.mean(errors_np)),
        "median": float(np.median(errors_np)),
        "min": float(np.min(errors_np)),
        "max": float(np.max(errors_np)),
    }

if __name__ == "__main__":
    main()
