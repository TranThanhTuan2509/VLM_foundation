# Copyright (c) Facebook, Inc. and its affiliates. All Rights Reserved
"""Datastructure to encapsulate the task-related information."""
from dataclasses import dataclass
from typing import Optional

import torch

from mtrl.utils.types import TensorType


@dataclass
class TaskInfo:
    __slots__ = ["encoding", "compute_grad"]
    encoding: Optional[TensorType]
    compute_grad: bool


NoneTaskInfo = TaskInfo(encoding=None, compute_grad=False)
# This is a special variable. It is used when we want `TaskInfo` to be None.
