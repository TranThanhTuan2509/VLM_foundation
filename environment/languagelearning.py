import os
import string
import random
import tempfile
import pybullet
import pybullet_data
from gym.spaces import Discrete, Box
import gym
from utils.random_env import random_env
from utils.utils import *
from reward.reward import Reward
from agent.roBERTa import TextEmbed
from utils.config import *
import open3d as o3d
from sklearn.cluster import DBSCAN

ROOT_PATH = os.path.abspath('.')

def root_path(target):
    return os.path.join(ROOT_PATH, 'asset', target)

class LanguageLearning(gym.Env):

    def __init__(self):

        self.dt = 1/480  # smaller dt gets better accuracy
        self.sim_step = 0
        pybullet.connect(pybullet.DIRECT)  # pybullet.GUI for local GUI.
        pybullet.configureDebugVisualizer(pybullet.COV_ENABLE_GUI, 0)
        pybullet.setPhysicsEngineParameter(enableFileCaching=0)
        assets_path = os.path.dirname(os.path.abspath(""))
        pybullet.setAdditionalSearchPath(assets_path)
        pybullet.setAdditionalSearchPath(pybullet_data.getDataPath())
        pybullet.setTimeStep(self.dt)

        self.encoder = TextEmbed()
        self.np_random = np.random.RandomState()
        self.action_space = Discrete(4)
        self.observation_space = Box(low=-np.inf, high=np.inf, shape=(768,), dtype=np.float32)
        self.action_type = None
        self.max_episode = None
        self.noise = True
        self.frame = 40
        self.episode = 0
        self.writer = None
        self.max_steps = 40

    def seed(self, seed):
        print('set seed')
        random.seed(seed)
        np.random.seed(seed)
        self.np_random.seed(seed)
        return [seed]

    def _load(self, config):
        ''' Generate object in env'''
        self.config = config  # required objects
        self.obj_ids = []
        self.obj_name_to_id = {}  # Object id
        self.object_properties = {}  # Object properties (width, length)
        self.object_aabbs = {}
        self.occlusion_rate = {}
        self.distance = 0

        pybullet.resetSimulation(pybullet.RESET_USE_DEFORMABLE_WORLD)
        pybullet.setGravity(0, 0, -9.8)

        # Temporarily disable rendering to load URDFs faster.
        pybullet.configureDebugVisualizer(pybullet.COV_ENABLE_RENDERING, 0)

        # Add robot.
        pybullet.loadURDF("plane.urdf", [0, 0, -0.001])

        # Add workspace.
        plane_shape = pybullet.createCollisionShape(pybullet.GEOM_BOX, halfExtents=[0.3, 0.3, 0.001])
        plane_visual = pybullet.createVisualShape(pybullet.GEOM_BOX, halfExtents=[0.3, 0.3, 0.001])
        plane_id = pybullet.createMultiBody(0, plane_shape, plane_visual, basePosition=[0, -0.5, 0])
        pybullet.changeVisualShape(plane_id, -1, rgbaColor=[0.2, 0.2, 0.2, 1.0])

        # Load objects according to config.
        obj_names = list(self.config['pick']) + list(self.config['place'])
        obj_xyz = np.zeros((0, 3))
        for obj_name in obj_names:
            if any(obj in obj_name for obj in list(obj_list.keys())):

                # Get random position 9cm+ from other objects. (5 for pick while 10 for place)
                while True:
                    rand_x = np.random.uniform(BOUNDS[0, 0] + 0.1, BOUNDS[0, 1] - 0.1)
                    rand_y = np.random.uniform(BOUNDS[1, 0] + 0.1, BOUNDS[1, 1] - 0.1)
                    rand_xyz = np.float32([rand_x, rand_y, 0.03]).reshape(1, 3)
                    if len(obj_xyz) == 0:
                        obj_xyz = np.concatenate((obj_xyz, rand_xyz), axis=0)
                        break
                    else:
                        nn_dist = np.min(np.linalg.norm(obj_xyz - rand_xyz, axis=1)).squeeze()
                        if nn_dist > 0.05:
                            obj_xyz = np.concatenate((obj_xyz, rand_xyz), axis=0)
                            break

                object_color = COLORS[obj_name.split(' ')[0]]
                object_type = obj_name.split(' ')[1]
                object_position = rand_xyz.squeeze()
                if object_type == 'block':
                    stack_type = np.random.choice([0, 1])
                    object_shape = pybullet.createCollisionShape(pybullet.GEOM_BOX, halfExtents=[0.02, 0.02, 0.02])
                    object_visual = pybullet.createVisualShape(pybullet.GEOM_BOX, halfExtents=[0.02, 0.02, 0.02])

                    if stack_type == 0:
                        num_blocks = np.random.randint(1, 4)
                        for i in range(num_blocks):
                            pos = object_position.copy()
                            pos[2] = 0.03 + i * (2 * 0.02 + 0.002)
                            block_id = pybullet.createMultiBody(
                                baseMass=0.01,
                                baseCollisionShapeIndex=object_shape,
                                baseVisualShapeIndex=object_visual,
                                basePosition=pos
                            )
                            self.obj_ids.append(block_id)
                            self.object_properties[block_id] = [0.02 * 2, 0.02 * 2]
                            object_color = COLORS[np.random.choice(list(COLORS.keys()))]
                            pybullet.changeVisualShape(block_id, -1, rgbaColor=object_color)
                            self.obj_name_to_id[f"{obj_name}_v{i}"] = block_id

                    elif stack_type == 1:
                        # --- Pyramid / tower (up to 3 floors) ---
                        num_floors = np.random.randint(1, 4)  # 2 or 3 floors
                        for floor in range(num_floors):
                            num_floor_blocks = num_floors - floor  # fewer per level
                            y_offset_start = -(num_floor_blocks - 1) * (2 * 0.02 + 0.002) / 2
                            for j in range(num_floor_blocks):
                                pos = object_position.copy()
                                pos[2] = 0.03 + floor * (2 * 0.02 + 0.002)
                                pos[0] += y_offset_start + j * (2 * 0.02 + 0.006)
                                block_id = pybullet.createMultiBody(
                                    baseMass=0.01,
                                    baseCollisionShapeIndex=object_shape,
                                    baseVisualShapeIndex=object_visual,
                                    basePosition=pos
                                )
                                self.obj_ids.append(block_id)
                                self.object_properties[block_id] = [0.02 * 2, 0.02 * 2]
                                object_color = COLORS[np.random.choice(list(COLORS.keys()))]
                                pybullet.changeVisualShape(block_id, -1, rgbaColor=object_color)
                                self.obj_name_to_id[f"{obj_name}_p{floor}{j}"] = block_id
                else:
                    if object_type == 'bowl':
                        object_position[2] = 0
                        object_id = pybullet.loadURDF(root_path("bowl/bowl.urdf"), object_position, useFixedBase=1)

                    elif object_type == 'container':
                        object_position[2] = 0
                        object_id = pybullet.loadURDF(root_path("container/container.urdf"), object_position, useFixedBase=1)

                    elif object_type in obj_list.keys():
                        object_position[2] = 0
                        object_id = pybullet.loadURDF(root_path(f"ycb_assets/0{obj_list[object_type]}_{object_type}.urdf"), object_position, useFixedBase=0)
                    aabb_min, aabb_max = pybullet.getAABB(object_id)
                    x_min, y_min, z_min = aabb_min
                    x_max, y_max, z_max = aabb_max

                    # Calculate dimensions
                    width = x_max - x_min  # Along x-axis
                    length = y_max - y_min  # Along y-axis

                    self.object_properties[object_id] = [width, length]
                    self.obj_ids.append(object_id)

                    pybullet.changeVisualShape(object_id, -1, rgbaColor=object_color)
                    self.obj_name_to_id[obj_name] = object_id

        # Re-enable rendering.
        pybullet.configureDebugVisualizer(pybullet.COV_ENABLE_RENDERING, 1)
        for _ in range(100):
            pybullet.stepSimulation()
        print('Environment reset: done.')

    def reset(self):
        '''Create observation, instruction, coordinate
        Returns:
            current state (a 768D vector)
        '''
        self._init_history()
        self.observation = {}
        self.cache_video = []  # for env visualization
        self.buffer = {"pick": [],
                       "place": []}
        self.achieved = []

        config, self.instruction, obj1, obj2 = random_env(self.action_type, seed=self.episode)  # 8-9 objects
        self._load(config, obj1, obj2)

        self.reward_func = Reward(env=self,
                                  correct_action=self.action_type,
                                  max_steps=self.max_steps,
                                  obj1=obj1,
                                  obj2=obj2
                                  )

        self.found_objects = list(config["pick"]) + list(config["place"])

        description = self._build_state(self.found_objects,
                                        self.instruction,
                                        self.achieved
                                        )
        self.observation = np.concatenate([self.encoder.get_sentence_embeddings(description).detach().cpu().numpy(),
                                           self.occuluded_rates,
                                           self.distance,
                                           False
                                           ])

        self.episode += 1
        return self.observation

    def step(self, action):
        """Perform actions. Evaluate actions through its subsequent sub-action
        Args:
            action: predicted action
        Returns:
            next state (a 768D vector)
        """
        self.buffer['pick'].append(self._read_info(self.obj_name_to_id[self.obj1]))
        self.buffer['place'].append(self._read_info(self.obj_name_to_id[self.obj2]))

        # Compute reward
        reward, done, success = self.reward_func.get_reward(
            buffer=self.buffer,
            found_objects=self.found_objects,
            predicted_action=str(self.info[0]),
            occluded_rates=self.occuluded_rates)

        if success and str(action) in ["1", "2", "3"]:
            self.found_objects.remove(self.obj1)
            self.achieved.append(self.instruction)

        description = self._build_state(self.found_objects,
                                        self.instruction,
                                        self.achieved,
                                        )
        self.observation = np.concatenate([self.encoder.get_sentence_embeddings(description).detach().cpu().numpy(),
                                           self.occuluded_rates,
                                           0 if not success else self.distance,
                                           success
                                           ])

        info = {'log': success}  # successful task log

        return self.observation, reward, done, info

    def _build_state(self, scene, achieved, command) -> list:
        '''state information arrangement
        Args:
            scene: existing objects' category
            achieved: task achievement
            command: required task

        Returns:
            List
        '''
        return ['#scene = {}\n' \
               '#command = {}\n' \
               '#done_task = {}\n' .format(scene, command, achieved)]

    def _read_info(self, obj_id):
        '''Update tracked object information
        Args:
            obj_id: object identification

        Returns:
            object center coordination
        '''
        if not obj_id:
            return 0.0

        aabb_min, aabb_max = pybullet.getAABB(obj_id)
        center = [(a + b) / 2 for a, b in zip(aabb_min, aabb_max)]

        return center

    def get_camera_image(self):
        image_size = (800, 800)
        fx = fy = 280  # lower than 800 for wider FOV
        cx = image_size[0] / 2
        cy = image_size[1] / 2

        intrinsics = (fx, 0, cx, 0, fy, cy, 0, 0, 1)
        color, _, _, _, intrinsics = self.render_image(image_size, intrinsics)
        return color, _, _, _, intrinsics

    def render_image_top(self,
                         image_size=(240, 240),
                         intrinsics=(2000., 0, 2000., 0, 2000., 2000., 0, 0, 1),
                         position=(0, -0.5, 5),
                         orientation=(0, np.pi, -np.pi / 2),
                         zrange=(0.01, 1.)):

        # Camera parameters.
        orientation = pybullet.getQuaternionFromEuler(orientation)
        noise = False

        # OpenGL camera settings.
        lookdir = np.float32([0, 0, 1]).reshape(3, 1)
        updir = np.float32([0, -1, 0]).reshape(3, 1)
        rotation = pybullet.getMatrixFromQuaternion(orientation)
        rotm = np.float32(rotation).reshape(3, 3)
        lookdir = (rotm @ lookdir).reshape(-1)
        updir = (rotm @ updir).reshape(-1)
        lookat = position + lookdir
        focal_len = intrinsics[0]
        znear, zfar = (0.01, 10.)
        viewm = pybullet.computeViewMatrix(position, lookat, updir)
        fovh = (image_size[0] / 2) / focal_len
        fovh = 180 * np.arctan(fovh) * 2 / np.pi

        # Notes: 1) FOV is vertical FOV 2) aspect must be float
        aspect_ratio = image_size[1] / image_size[0]
        projm = pybullet.computeProjectionMatrixFOV(fovh, aspect_ratio, znear, zfar)

        # Render with OpenGL camera settings.
        _, _, color, depth, segm = pybullet.getCameraImage(
            width=image_size[1],
            height=image_size[0],
            viewMatrix=viewm,
            projectionMatrix=projm,
            shadow=1,
            flags=pybullet.ER_SEGMENTATION_MASK_OBJECT_AND_LINKINDEX,
            renderer=pybullet.ER_BULLET_HARDWARE_OPENGL)

        # Get color image.
        color_image_size = (image_size[0], image_size[1], 4)
        color = np.array(color, dtype=np.uint8).reshape(color_image_size)
        color = color[:, :, :3]  # remove alpha channel
        if noise:
            color = np.int32(color)
            color += np.int32(np.random.normal(0, 3, color.shape))
            color = np.uint8(np.clip(color, 0, 255))

        # Get depth image.
        depth_image_size = (image_size[0], image_size[1])
        zbuffer = np.float32(depth).reshape(depth_image_size)
        depth = (zfar + znear - (2 * zbuffer - 1) * (zfar - znear))
        depth = (2 * znear * zfar) / depth
        if noise:
            depth += np.random.normal(0, 0.003, depth.shape)

        intrinsics = np.float32(intrinsics).reshape(3, 3)
        return color, depth, position, orientation, intrinsics, viewm, projm

    def render_image(self,
                     image_size=(720, 720),
                     intrinsics=(360., 0, 360., 0, 360., 360., 0, 0, 1),
                     noise=False
                     ):
        # Camera parameters.
        position = (0, -0.82, 0.3)
        orientation = (np.pi / 4 + np.pi/20, np.pi, np.pi)
        orientation = pybullet.getQuaternionFromEuler(orientation)
        zrange = (0.01, 10.)

        # OpenGL camera settings.
        lookdir = np.float32([0, 0, 1]).reshape(3, 1)
        updir = np.float32([0, -1, 0]).reshape(3, 1)
        rotation = pybullet.getMatrixFromQuaternion(orientation)
        rotm = np.float32(rotation).reshape(3, 3)
        lookdir = (rotm @ lookdir).reshape(-1)
        updir = (rotm @ updir).reshape(-1)
        lookat = position + lookdir
        focal_len = intrinsics[0]
        znear, zfar = (0.01, 10.)
        viewm = pybullet.computeViewMatrix(position, lookat, updir)
        fovh = (image_size[0] / 2) / focal_len
        fovh = 180 * np.arctan(fovh) * 2 / np.pi

        # Notes: 1) FOV is vertical FOV 2) aspect must be float
        aspect_ratio = image_size[1] / image_size[0]
        projm = pybullet.computeProjectionMatrixFOV(fovh, aspect_ratio, znear, zfar)

        # Render with OpenGL camera settings.
        _, _, color, depth, segm = pybullet.getCameraImage(
            width=image_size[1],
            height=image_size[0],
            viewMatrix=viewm,
            projectionMatrix=projm,
            shadow=1,
            flags=pybullet.ER_SEGMENTATION_MASK_OBJECT_AND_LINKINDEX,
            renderer=pybullet.ER_BULLET_HARDWARE_OPENGL)

        # Get color image.
        color_image_size = (image_size[0], image_size[1], 4)
        color = np.array(color, dtype=np.uint8).reshape(color_image_size)
        color = color[:, :, :3]  # remove alpha channel
        if noise:
            color = np.int32(color)
            color += np.int32(np.random.normal(0, 3, color.shape))
            color = np.uint8(np.clip(color, 0, 255))

        # Get depth image.
        depth_image_size = (image_size[0], image_size[1])
        zbuffer = np.float32(depth).reshape(depth_image_size)
        depth = (zfar + znear - (2 * zbuffer - 1) * (zfar - znear))
        depth = (2 * znear * zfar) / depth
        if noise:
            depth += np.random.normal(0, 0.003, depth.shape)

        intrinsics = np.float32(intrinsics).reshape(3, 3)
        return color, depth, position, orientation, intrinsics

    def backproject_depth_to_points(self, depth, intrinsics):
        """
        depth: (H, W) in meters
        intrinsics: 3x3 matrix [fx 0 cx; 0 fy cy; 0 0 1]
        returns: (N,3) numpy array of points in camera frame
        """
        H, W = depth.shape
        fx = intrinsics[0, 0]
        fy = intrinsics[1, 1]
        cx = intrinsics[0, 2]
        cy = intrinsics[1, 2]

        u = np.arange(W)
        v = np.arange(H)
        uu, vv = np.meshgrid(u, v)  # shape (H,W)

        z = depth
        valid = z > 0  # mask
        if not np.any(valid):
            return np.zeros((0, 3), dtype=np.float32)

        x = (uu - cx) * z / fx
        y = (vv - cy) * z / fy

        pts = np.stack((x, y, z), axis=-1)  # (H,W,3)
        pts = pts[valid]
        return pts.astype(np.float32)

    def transform_points(self, points, position, orientation):
        """
        position: (3,) world translation
        orientation: quaternion (x,y,z,w) or pybullet quaternion
        returns transformed points in world frame
        """
        # Convert quaternion -> rotation matrix (using open3d)
        q = orientation
        # open3d uses [w,x,y,z] for get_rotation_matrix_from_quaternion
        # If orientation is (x,y,z,w) (pybullet), convert:
        if len(q) == 4 and (abs(np.linalg.norm(q) - 1.0) < 1e-3):
            # detect pybullet order (x,y,z,w)
            # open3d expects [w,x,y,z]
            q_o3d = np.array([q[3], q[0], q[1], q[2]])
        else:
            q_o3d = np.array(q)

        R = o3d.geometry.get_rotation_matrix_from_quaternion(q_o3d)
        pts = (R @ points.T).T + np.array(position).reshape(1, 3)
        return pts

    def make_open3d_pcd(self, points, colors=None):
        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(points)
        if colors is not None:
            c = colors.reshape(-1, 3) / 255.0
            pcd.colors = o3d.utility.Vector3dVector(c)
        return pcd

    def fuse_two_views(self, depth1, intr1, pos1, ori1, color1,
                       depth2, intr2, pos2, ori2, color2,
                       voxel_size=0.005):
        # Backproject
        pts1 = self.backproject_depth_to_points(depth1, intr1)
        pts2 = self.backproject_depth_to_points(depth2, intr2)

        # Optionally also backproject colors per point if you want colored cloud
        # For simplicity here skip color mapping or set uniform color for each camera.
        pts1_world = self.transform_points(pts1, pos1, ori1)
        pts2_world = self.transform_points(pts2, pos2, ori2)

        pcd1 = self.make_open3d_pcd(pts1_world, colors=None)
        pcd2 = self.make_open3d_pcd(pts2_world, colors=None)

        # Merge and downsample
        pcd = pcd1 + pcd2
        pcd = pcd.voxel_down_sample(voxel_size=voxel_size)

        # Remove statistical outliers
        pcd, ind = pcd.remove_statistical_outlier(nb_neighbors=20, std_ratio=2.0)

        # Optional: estimate normals (useful for later ICP or plane segmentation)
        pcd.estimate_normals(search_param=o3d.geometry.KDTreeSearchParamHybrid(radius=0.02, max_nn=30))

        return pcd

    # clustering on the fused point cloud to separate objects
    def cluster_pcd_and_extract(self, pcd, eps=0.02, min_points=30):
        pts = np.asarray(pcd.points)
        if pts.shape[0] == 0:
            return []

        db = DBSCAN(eps=eps, min_samples=min_points).fit(pts)
        labels = db.labels_
        clusters = []
        for lbl in np.unique(labels):
            if lbl == -1:
                continue
            mask = (labels == lbl)
            cluster_pts = pts[mask]
            cluster_pcd = o3d.geometry.PointCloud()
            cluster_pcd.points = o3d.utility.Vector3dVector(cluster_pts)
            clusters.append(cluster_pcd)
        return clusters
