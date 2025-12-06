import os
import json
import numpy as np

# 配置路径
# gt_pose_path = "gsicp_data/tum_gsicpslam/rgbd_dataset_freiburg1_desk/sparse/gt/images.txt"
# est_pose_path = "/home/zhaoyibin/3DRE/dalunwen/nerfstudio/outputs/unnamed/splatfacto/2025-11-25_213619_pose/transforms_train.json"

# gt_pose_path = "gsicp_data/tum_gsicpslam/rgbd_dataset_freiburg1_floor/sparse/gt/images.txt"
# est_pose_path = "/home/zhaoyibin/3DRE/dalunwen/nerfstudio/outputs/unnamed/splatfacto/2025-11-25_223018_pose/transforms_train.json"

# gt_pose_path = "gsicp_data/tum/rgbd_dataset_freiburg1_360_colmap/sparse/gt/images.txt"
# est_pose_path = "/home/zhaoyibin/3DRE/dalunwen/nerfstudio/outputs/unnamed/splatfacto/360/unnamed/splatfacto/2025-11-28_111342_pose/transforms_train.json"

gt_pose_path = "gsicp_data/tum_colmap_clean/rgbd_dataset_freiburg3_cabinet/sparse/gt/images.txt"
est_pose_path = "/home/zhaoyibin/3DRE/dalunwen/nerfstudio/outputs/unnamed/splatfacto/tum/cabinet/unnamed/splatfacto/2025-11-30_230744_pose/transforms_train.json"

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
    """读取 COLMAP images.txt 格式"""
    images = {}
    with open(path, "r") as f:
        while True:
            line = f.readline()
            if not line:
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
            
            # Calculate camera center in world coordinates
            # t = -R * C  => C = -R^T * t
            R = qvec2rotmat(qvec)
            t = tvec
            center = -np.dot(R.T, t)
            
            # Store center and rotation (C2W)
            # Colmap stores R_wc (World to Camera), so we store R_wc.T = R_cw
            images[image_name] = (center, R.T)
            
            # Skip points line
            f.readline()
    return images

def read_nerfstudio_poses(path):
    """读取 Nerfstudio transforms.json 格式"""
    with open(path, 'r') as f:
        data = json.load(f)
    
    images = {}
    if isinstance(data, dict):
        frames = data.get('frames', [])
    elif isinstance(data, list):
        frames = data
    else:
        print(f"Error: Unknown JSON structure in {path}")
        return {}

    for frame in frames:
        file_path = frame['file_path']
        # transform_matrix 是 c2w (camera to world) 矩阵
        if 'transform_matrix' in frame:
            c2w = np.array(frame['transform_matrix'])
        elif 'transform' in frame:
            c2w = np.array(frame['transform'])
        else:
            print(f"Warning: No transform found for {file_path}")
            continue
        
        # c2w 的平移部分即为相机在世界坐标系下的中心
        if c2w.shape == (3, 4):
            c2w = np.vstack((c2w, np.array([0, 0, 0, 1])))
            
        w2c = np.linalg.inv(c2w)
        center = c2w[:3, 3]
        rotation = c2w[:3, :3]
        
        images[file_path] = (center, rotation)
        
    return images

def umeyama_alignment(x, y, with_scale=True):
    """
    Computes the Sim3 transformation between x and y.
    y = s * R * x + t
    """
    m, n = x.shape
    
    mx = x.mean(axis=1)
    my = y.mean(axis=1)
    
    xc = x - np.tile(mx, (n, 1)).T
    yc = y - np.tile(my, (n, 1)).T
    
    sx = np.mean(np.sum(xc**2, axis=0))
    
    Sxy = np.dot(yc, xc.T) / n
    
    U, D, V = np.linalg.svd(Sxy)
    S = np.eye(m)
    if np.linalg.det(Sxy) < 0:
        S[m-1, m-1] = -1
    
    R = np.dot(U, np.dot(S, V))
    
    s = 1.0
    if with_scale:
        s = np.trace(np.dot(np.diag(D), S)) / sx
        
    t = my - s * np.dot(R, mx)
    
    return s, R, t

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

def main():
    if not os.path.exists(gt_pose_path):
        print(f"GT path not found: {gt_pose_path}")
        return
    if not os.path.exists(est_pose_path):
        print(f"Est path not found: {est_pose_path}")
        return

    print(f"Reading GT poses from {gt_pose_path}...")
    gt_images_raw = read_colmap_images(gt_pose_path)
    print(f"Found {len(gt_images_raw)} GT poses.")
    
    print(f"Reading Est poses from {est_pose_path}...")
    est_images_raw = read_nerfstudio_poses(est_pose_path)
    print(f"Found {len(est_images_raw)} Est poses.")
    
    # Normalize keys to basename for matching (e.g. "rgb/1.png" vs "images/1.png" -> "1.png")
    gt_images = {os.path.basename(k): v for k, v in gt_images_raw.items()}
    est_images = {os.path.basename(k): v for k, v in est_images_raw.items()}

    # Find common images
    common_images = sorted(list(set(gt_images.keys()) & set(est_images.keys())))
    print(f"Found {len(common_images)} common images.")
    
    if len(common_images) < 3:
        print("Not enough common images for alignment.")
        # Print some examples to help debug
        if len(gt_images) > 0:
            print(f"Example GT key: {list(gt_images.keys())[0]}")
        if len(est_images) > 0:
            print(f"Example Est key: {list(est_images.keys())[0]}")
        return

    gt_points = []
    est_points = []
    gt_rotations = []
    est_rotations = []
    
    for name in common_images:
        gt_points.append(gt_images[name][0])
        gt_rotations.append(gt_images[name][1])
        est_points.append(est_images[name][0])
        est_rotations.append(est_images[name][1])
        
    gt_points = np.array(gt_points).T # (3, N)
    est_points = np.array(est_points).T # (3, N)
    
    # Align Est to GT
    s, R_align, t_align = umeyama_alignment(est_points, gt_points, with_scale=True)
    
    print(f"Alignment result:")
    print(f"Scale: {s}")
    print(f"Rotation:\n{R_align}")
    print(f"Translation: {t_align}")
    
    # Transform Est points
    est_points_aligned = s * np.dot(R_align, est_points) + t_align.reshape(3, 1)
    
    # Calculate translation error
    errors = np.linalg.norm(gt_points - est_points_aligned, axis=0)
    rmse = np.sqrt(np.mean(errors**2))
    mean_error = np.mean(errors)
    median_error = np.median(errors)
    min_error = np.min(errors)
    max_error = np.max(errors)
    
    print("-" * 30)
    print("Translation Error (ATE):")
    print(f"RMSE: {rmse:.6f}")
    print(f"Mean: {mean_error:.6f}")
    print(f"Median: {median_error:.6f}")
    print(f"Min: {min_error:.6f}")
    print(f"Max: {max_error:.6f}")
    
    # Calculate rotation error
    rot_errors = []
    for i in range(len(common_images)):
        R_gt = gt_rotations[i]
        R_est = est_rotations[i]
        
        # Align estimated rotation: R_est_aligned = R_align * R_est
        # Note: Umeyama computes alignment of coordinate systems.
        # If P_gt = s * R_align * P_est + t_align
        # Then the rotation of the frame in GT world is R_align * R_est
        R_est_aligned = np.dot(R_align, R_est)
        
        # Compute relative rotation: R_diff = R_est_aligned * R_gt^T
        R_diff = np.dot(R_est_aligned, R_gt.T)
        
        # Compute angle from trace
        trace = np.trace(R_diff)
        trace = np.clip((trace - 1) / 2, -1.0, 1.0)
        angle = np.arccos(trace) # in radians
        deg = np.degrees(angle)
        rot_errors.append(min(deg, 180 - deg))
        # rot_errors.append(deg)
        
    rot_errors = np.array(rot_errors)
    r_rmse = np.sqrt(np.mean(rot_errors**2))
    r_mean = np.mean(rot_errors)
    r_median = np.median(rot_errors)
    r_min = np.min(rot_errors)
    r_max = np.max(rot_errors)
    
    print("-" * 30)
    print("Rotation Error (degrees):")
    print(f"RMSE: {r_rmse:.6f}")
    print(f"Mean: {r_mean:.6f}")
    print(f"Median: {r_median:.6f}")
    print(f"Min: {r_min:.6f}")
    print(f"Max: {r_max:.6f}")
    print("-" * 30)
    
    # Save aligned poses to PLY file
    ply_path = "aligned_poses_nerfstudio.ply"
    save_poses_ply(ply_path, gt_points, est_points_aligned)

if __name__ == "__main__":
    main()
