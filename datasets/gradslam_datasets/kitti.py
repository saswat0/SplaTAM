import os
from typing import List, Optional

import cv2
import numpy as np
import pykitti
import torch
from PIL import Image

from . import datautils
from .basedataset import GradSLAMDataset, as_intrinsics_matrix


class KITTIDataset(GradSLAMDataset):    
    # KITTI Odometry dataset loader (inspired from pykitti)

    def __init__(
        self,
        config_dict,
        basedir,
        sequence,
        stride: Optional[int] = None,
        start: Optional[int] = 0,
        end: Optional[int] = -1,
        desired_height: Optional[int] = 188,
        desired_width: Optional[int] = 621,
        **kwargs,
    ):
        self._pykitti = pykitti.odometry(basedir, sequence)
        self.T_cam2_velo = self._pykitti.calib.T_cam2_velo
        self.P_rect_20 = self._pykitti.calib.P_rect_20
        self.K_cam2 = self._pykitti.calib.K_cam2

        super().__init__(
            config_dict,
            stride=stride,
            start=start,
            end=end,
            desired_height=desired_height,
            desired_width=desired_width,
            **kwargs,
        )

    def get_filepaths(self):
        color_paths = self._pykitti.cam2_files
        depth_paths = self._pykitti.velo_files
        return color_paths, depth_paths, None

    def load_poses(self) -> List[torch.Tensor]:
        # c2w
        T2 = np.eye(4, dtype=np.float64)
        T2[0, 3] = self.P_rect_20[0, 3] / self.P_rect_20[0, 0]
        T2_inv = np.linalg.inv(T2)

        poses = []
        for T_w_cam0 in self._pykitti.poses:
            T_w_cam2 = T_w_cam0 @ T2_inv
            poses.append(torch.from_numpy(T_w_cam2).float())
        return poses

    def __getitem__(self, index):
        color_path = self.color_paths[index]
        velo_path = self.depth_paths[index]

        color = np.array(Image.open(color_path).convert("RGB"), dtype=float)
        color = self._preprocess_color(color)
        color = torch.from_numpy(color)

        depth = self._velo_to_depth(velo_path)
        depth = torch.from_numpy(depth)

        K = as_intrinsics_matrix([self.fx, self.fy, self.cx, self.cy])
        K = torch.from_numpy(K)
        K = datautils.scale_intrinsics(
            K, self.height_downsample_ratio, self.width_downsample_ratio
        )
        intrinsics = torch.eye(4).to(K)
        intrinsics[:3, :3] = K

        pose = self.transformed_poses[index]

        return (
            color.to(self.device).type(self.dtype),
            depth.to(self.device).type(self.dtype),
            intrinsics.to(self.device).type(self.dtype),
            pose.to(self.device).type(self.dtype),
        )

    def _velo_to_depth(self, velo_path: str) -> np.ndarray:
        # velodyne .bin scan to float32 depth map
        pts = np.fromfile(velo_path, dtype=np.float32).reshape(-1, 4)[:, :3]
        N = len(pts)

        pts_h = np.hstack([pts, np.ones((N, 1), dtype=np.float32)])
        pts_cam = self.T_cam2_velo @ pts_h.T

        in_front = pts_cam[2] > 0
        pts_cam = pts_cam[:, in_front]

        z = pts_cam[2]

        u = np.round(self.K_cam2[0, 0] * pts_cam[0] / z + self.K_cam2[0, 2]).astype(np.int32)
        v = np.round(self.K_cam2[1, 1] * pts_cam[1] / z + self.K_cam2[1, 2]).astype(np.int32)

        valid = (u >= 0) & (u < self.orig_width) & (v >= 0) & (v < self.orig_height)
        u, v, z = u[valid], v[valid], z[valid]

        depth = np.zeros((self.orig_height, self.orig_width), dtype=np.float32)
        depth[v, u] = z

        depth = cv2.resize(
            depth,
            (self.desired_width, self.desired_height),
            interpolation=cv2.INTER_NEAREST,
        )
        depth = self._fill_depth_nn(depth)
        return depth[:, :, np.newaxis]

    def _fill_depth_nn(self, depth: np.ndarray, max_fill_px: int = 10) -> np.ndarray:
        # attempt at fixing sparse depth maps by interpolation (didn't work)
        from scipy.ndimage import distance_transform_edt
        valid = depth > 0
        if valid.all() or not valid.any():
            return depth
        dist, (row_idx, col_idx) = distance_transform_edt(
            ~valid, return_indices=True
        )
        filled = depth[row_idx, col_idx]
        # Only propagate into pixels that are close enough to a real lidar hit
        filled[dist > max_fill_px] = 0.0
        return filled
