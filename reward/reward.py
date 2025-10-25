from utils.utils import *
import os

ROOT_PATH = os.path.abspath('.')

def root_path(target):
    return os.path.join(ROOT_PATH, 'asset', target)

class Reward:
    def __init__(self,
                 env=None,
                 correct_action=None,
                 config=root_path('params/reward.xml'),
                 max_steps=100,
                 obj1=None,
                 obj2=None
                 ):
        """
        env: training environment attribute
        correct_action: the true action label (e.g., 'pick')
        max_steps: maximum steps per episode to prevent infinite loops
        ob1: pick object id
        ob2: place object id
        """
        self.env = env
        self.correct = correct_action
        self.step = 0  # for terminating
        self.max_steps = max_steps
        self.obj1 = obj1
        self.obj2 = obj2
        self._read_specs_from_config(config)

    def _read_specs_from_config(self,
                                robot_configs: str
                                ):
        """Read the specs of the reward params from the config xml file.
                - threshold0: success distance threshold.
                - threshold0: object distance threshold.
                - sigma0: scaling factor of the reward 0
                - sigma1: scaling factor of the reward 1
                - sigma2: scaling factor of the reward 2
                - sigma3: scaling factor of the reward 3

            Args:
                robot_configs (str): path to 'reward.xml'
            """
        root, root_name = get_config_root_node(config_file_name=robot_configs)
        robot_name = root_name[0]

        self.dist_threshold = read_config_from_node(
            root, "r" + self.correct, "threshold0", float
        )[0]
        self.obj_threshold = read_config_from_node(
            root, "r" + self.correct, "threshold1", float
        )[0]

        sigma = []
        for i in range(4):
            value = read_config_from_node(
                root, "r" + self.correct, f"sigma{i}", float
            )[0]
            sigma.append(value)

        self.sigma0, self.sigma1, self.sigma2, self.sigma3 = sigma

    def _is_existing(self,
                     scene,
                     obj1,
                     obj2
                     ):
        score = 0
        obj, obj2 = obj1.lowercase(), obj2.lowercase()

        if obj1 in scene:
            score += 0.5
            if obj2 in scene:
                score += 0.5
            else:
                score -= 1
        else:
            score -= 1

        return score

    def get_reward(self,
                   buffer: dict,
                   found_objects: list,
                   predicted_action: str,
                   occluded_rates: dict
                   ):
        """Compute reward and done flag for the current step.
        Args:
            buffer: intermediate information in environment
            found_objects: observed objects in the scene
            predicted_action: the agent's predicted action
            occluded_rates: IoU score of the objects
        Returns:
            float: reward/ penalty
            bool: done signal
        """
        self.step += 1

        # Penalize incorrect action prediction
        if self.correct != predicted_action:
            return -1.0, False, False

        # Check if episode exceeds max steps
        if self.step == self.max_steps:
            return -0.5, True, False  # penalty if the task isn't successful

        # Prioritize closer object-target pairs
        if not buffer['place'][-1]:
            # distance between pick and place object
            reward_3 = buffer['place'][-1]
        else:
            reward_3 = 0.05/np.linalg.norm(buffer['pick'][-1] - buffer['place'][-1])

        # Compute total
        constraint = occluded_rates[self.env.obj_name_to_id[self.obj1]] + \
                     occluded_rates[self.env.obj_name_to_id[self.obj2]] if self.obj2 else 0.0

        reward_1 = 1.0  # reward for action matching
        reward_2 = self._is_existing(found_objects, self.obj1, self.obj2)  # reward or penalize to existing objects

        total_reward = reward_1 + reward_2 + reward_3 - constraint

        return total_reward, False, True if total_reward > 1.8 else False
