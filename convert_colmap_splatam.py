import argparse
import os
import glob
import shutil

import cv2
import numpy as np
from scipy.spatial.transform import Rotation


def parse_cameras_txt(path):
    cameras = {}
    with open(path, "r") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split()
            cam_id = int(parts[0])
            model = parts[1]
            width = int(parts[2])
            height = int(parts[3])
            params = list(map(float, parts[4:]))
            cameras[cam_id] = {
                "model": model,
                "width": width,
                "height": height,
                "params": params,
            }
    return cameras


def parse_images_txt(path):
    images = []
    with open(path, "r") as f:
        lines = [l.strip() for l in f if l.strip() and not l.startswith("#")]

    for i in range(0, len(lines), 1):
        parts = lines[i].split()
        image_id = int(parts[0])
        qw, qx, qy, qz = map(float, parts[1:5])
        tx, ty, tz = map(float, parts[5:8])
        camera_id = int(parts[8])
        name = parts[9]

        R = Rotation.from_quat([qx, qy, qz, qw]).as_matrix()  # scipy uses [x,y,z,w]
        w2c = np.eye(4)
        w2c[:3, :3] = R
        w2c[:3, 3] = [tx, ty, tz]
        c2w = np.linalg.inv(w2c)
        images.append({
            "image_id": image_id,
            "name": name,
            "camera_id": camera_id,
            "c2w": c2w,
        })

    images.sort(key=lambda x: x["name"])
    return images


def convert(args):
    cameras = parse_cameras_txt(os.path.join(args.input_dir, "sparse", "0", "cameras.txt"))
    images = parse_images_txt(os.path.join(args.input_dir, "sparse", "0", "images.txt"))

    cam = list(cameras.values())[0]
    fx, fy, cx, cy = cam["params"]
    width, height = cam["width"], cam["height"]

    depth_dir = os.path.join(args.input_dir, args.depth_subdir)
    depth_files = sorted(glob.glob(os.path.join(depth_dir, "*")))
    rgb_dir = os.path.join(args.input_dir, args.rgb_subdir)
    rgb_files = sorted(glob.glob(os.path.join(rgb_dir, "*")))

    rgb_name_to_path = {}
    for p in rgb_files:
        rgb_name_to_path[os.path.basename(p)] = p

    results_dir = os.path.join(args.output_dir, "results")
    os.makedirs(results_dir, exist_ok=True)

    depth_by_index = sorted(depth_files)
    depth_name_to_path = {}
    for p in depth_files:
        stem = os.path.splitext(os.path.basename(p))[0]
        depth_name_to_path[stem] = p

    traj_lines = []
    frame_idx = 0

    for img_info in images:
        rgb_name = img_info["name"]
        rgb_path = rgb_name_to_path.get(rgb_name)

        rgb_stem = os.path.splitext(rgb_name)[0]
        if rgb_stem in depth_name_to_path:
            depth_path = depth_name_to_path[rgb_stem]
        elif frame_idx < len(depth_by_index):
            depth_path = depth_by_index[frame_idx]
        else:
            continue

        out_rgb = os.path.join(results_dir, f"frame{frame_idx:06d}.jpg")
        img = cv2.imread(rgb_path)
        cv2.imwrite(out_rgb, img)

        depth_raw = cv2.imread(depth_path, cv2.IMREAD_UNCHANGED)
        out_depth = os.path.join(results_dir, f"depth{frame_idx:06d}.png")
        d = depth_raw[:,:,0].copy()
        d[d == 65535] = 0
        cv2.imwrite(out_depth, d)

        c2w = img_info["c2w"]
        traj_lines.append(" ".join(f"{v:.10f}" for v in c2w.flatten()))

        frame_idx += 1

    traj_path = os.path.join(args.output_dir, "traj.txt")
    with open(traj_path, "w") as f:
        f.write("\n".join(traj_lines) + "\n")

    yaml_path = os.path.join(args.output_dir, "camera.yaml")
    yaml_content = f"""dataset_name: 'replica'
camera_params:
  image_height: {height}
  image_width: {width}
  fx: {fx}
  fy: {fy}
  cx: {cx}
  cy: {cy}
  png_depth_scale: {args.depth_scale}
  crop_edge: 0
"""
    with open(yaml_path, "w") as f:
        f.write(yaml_content)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Convert COLMAP + depth to Replica format")
    parser.add_argument("--input_dir", required=True)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--rgb_subdir", default="images")
    parser.add_argument("--depth_subdir", default="depth")
    parser.add_argument("--depth_scale", type=float, default=1.0)
    args = parser.parse_args()
    convert(args)