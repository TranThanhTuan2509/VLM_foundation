import sys
import os

# Add parent directory (LLMs_foundation/) to sys.path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from config import *
import numpy as np


def make_options(action=None, pick_targets=None, place_targets=None, termination_string="done()"):
    options = []
    option = "robot.{}({}{})".format(low_level_form[action],
                                     pick_targets,
                                     (", " + place_targets) if place_targets and action in ["2", "3"] else "")
    options.append(option)

    # options.append(termination_string)
    # print("Considering", len(options), "options")
    return options, pick_targets, place_targets if action in ["2", "3"] else None

def random_env(action, seed):
    """
      Randomly initialize the environment for DRL training
    """
    np.random.seed(seed)
    k1 = 6
    k2 = 4
    # Get pick and place items
    pick_items = list(PICK_TARGETS.keys())
    pick_items = np.random.choice(pick_items, size=k1, replace=False)

    # Ensure place_items doesn't overlap with pick_items
    place_items = list(PLACE_TARGETS.keys())
    for pick_item in pick_items:
        if pick_item in place_items:  # Check before removing
            place_items.remove(pick_item)

    # If we don't have enough place items after removal, adjust k2
    if len(place_items) < k2:
        k2 = len(place_items)
    place_items = np.random.choice(place_items, size=k2, replace=False)

    # Create config for environment
    config = {'pick': pick_items, 'place': place_items}
    # Random instruction
    instruction, obj1, obj2 = make_options(str(action),
                               pick_items[np.random.randint(0, 4)],
                               place_items[np.random.randint(0, 4)])

    return config, instruction, obj1, obj2

# print(random_env(np.random.randint(0, 4), np.random.randint(0, 10000))[0])
# print(np.zeros((0, 3)))