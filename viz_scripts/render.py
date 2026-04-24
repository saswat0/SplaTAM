import os
import sys
import argparse
import torch
import torch.nn.functional as F
import torchvision
import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm
from importlib.machinery import SourceFileLoader

_BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, _BASE_DIR)

from diff_gaussian_rasterization import GaussianRasterizer as Renderer
from utils.recon_helpers import setup_camera
from utils.slam_external import build_rotation


def load_scene(npz_path, viz_w, viz_h):
    all_params = dict(np.load(npz_path, allow_pickle=True))

    org_width = int(all_params['org_width'])
    org_height = int(all_params['org_height'])
    intrinsics = all_params['intrinsics']
    k = intrinsics[:3, :3].copy()
    k[0, :] *= viz_w / org_width
    k[1, :] *= viz_h / org_height

    gt_w2c_all = all_params.get('gt_w2c_all_frames')  # [T, 4, 4] or None

    params = {key: torch.tensor(all_params[key]).cuda().float()
              for key in all_params
              if key not in ['org_width', 'org_height', 'w2c', 'intrinsics',
                             'gt_w2c_all_frames', 'keyframe_time_indices']}

    # Build per-frame w2c from stored camera poses
    num_frames = params['cam_unnorm_rots'].shape[-1]
    all_w2c = []
    for t in range(num_frames):
        cam_rot = F.normalize(params['cam_unnorm_rots'][..., t])
        cam_tran = params['cam_trans'][..., t]
        w2c = torch.eye(4).cuda().float()
        w2c[:3, :3] = build_rotation(cam_rot)
        w2c[:3, 3] = cam_tran
        all_w2c.append(w2c.cpu().numpy())

    # Handle isotropic vs anisotropic scales
    if params['log_scales'].shape[-1] == 1:
        log_scales = params['log_scales'].repeat(1, 3)
    else:
        log_scales = params['log_scales']

    rendervar = {
        'means3D': params['means3D'],
        'colors_precomp': params['rgb_colors'],
        'rotations': F.normalize(params['unnorm_rotations']),
        'opacities': torch.sigmoid(params['logit_opacities']),
        'scales': torch.exp(log_scales),
        'means2D': torch.zeros_like(params['means3D'], device="cuda"),
    }

    return rendervar, all_w2c, gt_w2c_all, k, num_frames


def plot_trajectories(all_w2c, gt_w2c_all, save_path):
    def centers(w2c_list):
        return np.array([np.linalg.inv(np.array(m))[:3, 3] for m in w2c_list])

    pred_pts = centers(all_w2c)
    gt_pts = centers(list(gt_w2c_all))

    # Both relative to frame 0: removes coordinate origin offset and unit mismatch.
    # Predicted cam_trans is in depth units and GT is in COLMAP world units.
    # Subtracting frame 0 makes both start at the origin so the trajectory shapes and drift are directly comparable.
    pred_pts = pred_pts - pred_pts[0]
    gt_pts = gt_pts - gt_pts[0]

    # scale is predicted to GT units using the ratio of trajectory extents
    pred_extent = np.max(np.linalg.norm(pred_pts, axis=1)) + 1e-8
    gt_extent = np.max(np.linalg.norm(gt_pts, axis=1)) + 1e-8
    scale = gt_extent / pred_extent
    pred_pts_scaled = pred_pts * scale

    fig, ax = plt.subplots(figsize=(8, 8))

    ax.plot(gt_pts[:, 0], gt_pts[:, 2], color='red', linewidth=3, alpha=0.4, label='GT')
    ax.plot(pred_pts_scaled[:, 0], pred_pts_scaled[:, 2], color='blue',
            linewidth=1.5, linestyle='--', label=f'Predicted (×{scale:.1f})')
    ax.plot(gt_pts[0, 0], gt_pts[0, 2], 'rs', markersize=8)
    ax.plot(pred_pts_scaled[0, 0], pred_pts_scaled[0, 2], 'b^', markersize=8)
    ax.set_xlabel('X')
    ax.set_ylabel('Z')
    ax.set_aspect('equal')
    ax.legend()
    ax.set_title('X-Z plane')

    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()

def render_frame(w2c, k, rendervar, viz_w, viz_h, near, far):
    with torch.no_grad():
        cam = setup_camera(viz_w, viz_h, k, w2c, near, far)
        im, _, depth = Renderer(raster_settings=cam)(**rendervar)
        return im, depth


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("config")
    parser.add_argument("npz")
    parser.add_argument("--dest", default="render_out")
    args = parser.parse_args()

    experiment = SourceFileLoader(os.path.basename(args.config), args.config).load_module()
    config = experiment.config
    viz_cfg = config['viz']
    viz_w = viz_cfg['viz_w']
    viz_h = viz_cfg['viz_h']
    near = viz_cfg['viz_near']
    far = viz_cfg['viz_far']
    os.makedirs(args.dest, exist_ok=True)

    rendervar, all_w2c, gt_w2c_all, k, num_frames = load_scene(args.npz, viz_w, viz_h)
    plot_trajectories(all_w2c, gt_w2c_all, os.path.join(args.dest, "trajectories.png"))

    for frame in tqdm(range(num_frames), desc="Rendering"):
        im, _ = render_frame(all_w2c[frame], k, rendervar, viz_w, viz_h, near, far)
        torchvision.utils.save_image(im.detach().cpu(), f"{args.dest}/{frame:05d}.png")