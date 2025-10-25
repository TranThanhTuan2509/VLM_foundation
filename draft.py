import pybullet as p
import numpy as np
from environment.languagelearning import LanguageLearning
import imageio
import pybullet
import open3d as o3d


config = {
    'pick':  ['red block', 'yellow block'],
    'place': ['brown container']
}

env = LanguageLearning()

np.random.seed(35)
obs = env._load(config)

# -----------------------------
# Get image + intrinsics: front
# -----------------------------
color_f, depth_f, pos_f, ori_f, intrinsics = env.render_image()
intr_f = np.array(intrinsics).reshape(3, 3)

# -----------------------------
# Get image + intrinsics: top
# -----------------------------
color_t, depth_t, pos_t, ori_t, intr_t, viewm, projm = env.render_image_top()
intr_t = np.array(intr_t).reshape(3, 3)

# -----------------------------
# Fuse point clouds
# -----------------------------
pcd = env.fuse_two_views(
    depth_f, intr_f, pos_f, ori_f, color_f,
    depth_t, intr_t, pos_t, ori_t, color_t,
    voxel_size=0.005
)

# Visualize fused cloud
o3d.visualization.draw_geometries([pcd])

# -----------------------------
# Save a snapshot (front RGB)
# -----------------------------
img = color_f  # front camera RGB frame

# Heuristic orientation check
if img.shape[0] < img.shape[1]:
    img = np.flipud(img.transpose(1, 0, 2))

imageio.imwrite("env_snapshot.png", img)

# def get_transform_matrix(pos, ori):
#     """Convert pos (xyz) and ori (quaternion) into 4x4 transform matrix."""
#     rot = np.array(p.getMatrixFromQuaternion(ori)).reshape(3, 3)
#     T = np.eye(4)
#     T[:3, :3] = rot
#     T[:3, 3] = np.array(pos)
#     return T
#
# # Example: block coordinate in front camera frame
# p_f = np.array([x_f, y_f, z_f, 1.0])
#
# # Build transforms
# T_fw = get_transform_matrix(pos_f, ori_f)   # front → world
# T_tw = get_transform_matrix(pos_t, ori_t)   # top   → world
#
# # Convert: front → world → top
# p_w = T_fw @ p_f
# p_t = np.linalg.inv(T_tw) @ p_w
#
# # Now p_t[:3] is the block position in top camera coordinates
# print("Block in top camera frame:", p_t[:3])

