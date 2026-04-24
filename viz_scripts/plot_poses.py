import argparse
import importlib.machinery
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def quat_to_rot(q: np.ndarray) -> np.ndarray:
    # unnorm quats to R
    q = q / (np.linalg.norm(q, axis=1, keepdims=True) + 1e-8)
    w, x, y, z = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    R = np.stack([
        1 - 2*(y*y + z*z),  2*(x*y - w*z),      2*(x*z + w*y),
        2*(x*y + w*z),       1 - 2*(x*x + z*z),  2*(y*z - w*x),
        2*(x*z - w*y),       2*(y*z + w*x),       1 - 2*(x*x + y*y),
    ], axis=1).reshape(-1, 3, 3)
    return R


def w2c_to_cam_centers(R: np.ndarray, t: np.ndarray) -> np.ndarray:
    return np.einsum("nij,nj->ni", R.transpose(0, 2, 1), -t)


def load_config(cfg_path: str) -> dict:
    loader = importlib.machinery.SourceFileLoader("cfg", cfg_path)
    mod = loader.load_module()
    return mod.config


def umeyama_align(model: np.ndarray, data: np.ndarray):
    # simple ax=b alignment
    N = model.shape[1]
    model_c = model - model.mean(1, keepdims=True)
    data_c  = data  - data.mean(1, keepdims=True)
    sigma_model = (model_c ** 2).sum() / N
    W = (data_c @ model_c.T) / N
    U, d, Vh = np.linalg.svd(W)
    S = np.eye(3)
    if np.linalg.det(U) * np.linalg.det(Vh) < 0:
        S[2, 2] = -1
    rot   = U @ S @ Vh
    scale = float(np.trace(np.diag(d) @ S) / (sigma_model + 1e-12))
    trans = data.mean(1, keepdims=True) - scale * rot @ model.mean(1, keepdims=True)
    aligned = scale * rot @ model + trans
    errors  = np.linalg.norm(aligned - data, axis=0)
    return scale, rot, trans, errors


def compute_ate(gt_centers: np.ndarray, pred_centers: np.ndarray):
    # error after alignment
    gt   = gt_centers.T    # (3, N)
    pred = pred_centers.T  # (3, N)
    scale, _, _, errors = umeyama_align(pred, gt)
    return {
        "scale":    scale,
        "rmse":     float(np.sqrt((errors ** 2).mean())),
        "mean":     float(errors.mean()),
        "median":   float(np.median(errors)),
        "max":      float(errors.max()),
        "per_frame": errors,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("config", help="Path to splatam config .py")
    parser.add_argument("--out", default=None, help="Output PNG path (default: <workdir>/poses.png)")
    args = parser.parse_args()

    cfg = load_config(args.config)
    run_dir = os.path.join(cfg["workdir"], cfg["run_name"])
    params_path = os.path.join(run_dir, "params.npz")

    if not os.path.exists(params_path):
        sys.exit(f"params.npz not found at {params_path}")

    data = np.load(params_path)

    trans = data["cam_trans"][0].T
    quats = data["cam_unnorm_rots"][0].T
    R_pred = quat_to_rot(quats)
    pred_centers = w2c_to_cam_centers(R_pred, trans)

    gt_w2c = data["gt_w2c_all_frames"]
    R_gt = gt_w2c[:, :3, :3]
    t_gt = gt_w2c[:, :3, 3]
    gt_centers = w2c_to_cam_centers(R_gt, t_gt)

    N = pred_centers.shape[0]
    print(f"Loaded {N} frames from {params_path}")

    ate = compute_ate(gt_centers, pred_centers)
    pred_T = pred_centers.T; gt_T = gt_centers.T
    pred_c = pred_T - pred_T.mean(1, keepdims=True)
    gt_c   = gt_T   - gt_T.mean(1, keepdims=True)
    sigma_m = (pred_c ** 2).sum() / N
    W = (gt_c @ pred_c.T) / N
    U, sv, Vh = np.linalg.svd(W)
    S = np.eye(3)
    if np.linalg.det(U) * np.linalg.det(Vh) < 0: S[2, 2] = -1
    R_align = U @ S @ Vh
    t_align  = gt_T.mean(1, keepdims=True) - ate['scale'] * R_align @ pred_T.mean(1, keepdims=True)
    pred_aligned = (ate['scale'] * R_align @ pred_T + t_align).T  # (N, 3)

    print(f"\nATE (Sim3-aligned / Umeyama, camera centres):")
    print(f"  Scale  : {ate['scale']:.4f}  (pred × scale ≈ GT units)")
    print(f"  RMSE   : {ate['rmse']:.4f}")

    # By chatgpt. verified
    planes = [
        ("XY", 0, 1, "X (m)", "Y (m)"),
        ("XZ", 0, 2, "X (m)", "Z (m)"),
        ("YZ", 1, 2, "Y (m)", "Z (m)"),
    ]

    fig = plt.figure(figsize=(18, 15))
    fig.suptitle(
        f"Camera trajectory — {cfg['run_name']}  ({N} frames)\n"
        f"ATE (Sim3)  scale={ate['scale']:.2f}  RMSE={ate['rmse']:.3f}  "
        f"Mean={ate['mean']:.3f}  Median={ate['median']:.3f}  Max={ate['max']:.3f}",
        fontsize=12,
    )
    axes = np.array([
        [fig.add_subplot(3, 3, i) for i in range(1, 4)],
        [fig.add_subplot(3, 3, i) for i in range(4, 7)],
    ])

    color_idx = np.linspace(0, 1, N)

    # Compute axis limits from GT with 10% padding
    gt_lims = []
    for xi, yi in [(0, 1), (0, 2), (1, 2)]:
        xmin, xmax = gt_centers[:, xi].min(), gt_centers[:, xi].max()
        ymin, ymax = gt_centers[:, yi].min(), gt_centers[:, yi].max()
        cx, cy = (xmin + xmax) / 2, (ymin + ymax) / 2
        half = max(xmax - xmin, ymax - ymin) / 2 * 1.15
        gt_lims.append((cx - half, cx + half, cy - half, cy + half))

    row_data = [
        ("GT", gt_centers, "Blues", "navy"),
        (f"Predicted (Sim3-aligned, scale={ate['scale']:.1f})", pred_aligned, "Reds", "darkred"),
    ]

    for row, (label, centers, cmap, star_color) in enumerate(row_data):
        for col, (name, xi, yi, xl, yl) in enumerate(planes):
            ax = axes[row, col]
            xlim = gt_lims[col][:2]
            ylim = gt_lims[col][2:]

            # Mask points within the GT-scale window so colormap isn't dominated by outliers
            in_view = (
                (centers[:, xi] >= xlim[0]) & (centers[:, xi] <= xlim[1]) &
                (centers[:, yi] >= ylim[0]) & (centers[:, yi] <= ylim[1])
            )
            visible = centers[in_view]
            cidx_vis = color_idx[in_view]

            if len(visible) > 0:
                ax.scatter(visible[:, xi], visible[:, yi],
                           c=cidx_vis, cmap=cmap, s=4, alpha=0.8, zorder=2)

            # start/end markers (clipped to view)
            ax.scatter(centers[0, xi], centers[0, yi],
                       c="green", s=80, marker="*", zorder=5, label="start")
            ax.scatter(centers[-1, xi], centers[-1, yi],
                       c=star_color, s=80, marker="X", zorder=5, label="end")

            pct = 100 * in_view.sum() / N
            title = f"{label} — {name}" + (f"  ({pct:.0f}% in view)" if pct < 100 else "")
            ax.set_title(title, fontsize=9)
            ax.set_xlabel(xl)
            ax.set_ylabel(yl)
            ax.set_xlim(xlim)
            ax.set_ylim(ylim)
            ax.set_aspect("equal")
            ax.grid(True, alpha=0.3)
            ax.legend(loc="upper left", fontsize=8)

    # ---- Row 3: per-frame ATE ----
    ax_ate = fig.add_subplot(3, 1, 3)
    frames = np.arange(N)
    ax_ate.plot(frames, ate["per_frame"], lw=0.8, color="steelblue", alpha=0.9)
    ax_ate.axhline(ate["rmse"],   color="red",    lw=1.2, ls="--", label=f"RMSE  {ate['rmse']:.3f} m")
    ax_ate.axhline(ate["mean"],   color="orange", lw=1.2, ls="--", label=f"Mean  {ate['mean']:.3f} m")
    ax_ate.axhline(ate["median"], color="green",  lw=1.2, ls=":",  label=f"Median {ate['median']:.3f} m")
    ax_ate.set_xlabel("Frame")
    ax_ate.set_ylabel("Translation error (m)")
    ax_ate.set_title(f"Per-frame ATE (Sim3-aligned, scale={ate['scale']:.2f})")
    ax_ate.legend(fontsize=9)
    ax_ate.grid(True, alpha=0.3)

    plt.tight_layout()

    out_path = args.out or os.path.join(run_dir, "poses.png")
    plt.savefig(out_path, dpi=150)
    print(f"Saved → {out_path}")


if __name__ == "__main__":
    main()
