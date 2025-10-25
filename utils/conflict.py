from typing import Dict, List, Tuple, Any

class Conflict:
    def __int__(self):
        pass

    def position_label(self, coord, x_min, x_max, depth_min, depth_max, y_min, y_max):
        """
        Args:
            coord: (x, y, depth)
            *_min/_max: bounds for each axis
        Returns:
            str: position label
        """
        x, y, depth,_, _ = coord
        labels = []

        if depth == depth_min:
            labels.append("top")
        elif depth == depth_max:
            labels.append("bottom")
        else:
            labels.append("middle-depth")

        if x == x_min:
            labels.append("left")
        elif x == x_max:
            labels.append("right")
        else:
            labels.append("center-x")

        if y == y_max:
            labels.append("above")
        elif y == y_min:
            labels.append("under")
        else:
            labels.append("middle-y")

        return "_".join(labels)

    def rename(self, obj_list, same_list):
        """
        Add positional labels to object names and update instructions
        """
        if not same_list:
            return

        # Get coordinate bounds
        xs = [coord[0] for _, coord, _ in same_list]
        ys = [coord[1] for _, coord, _ in same_list]
        depths = [coord[2] for _, coord, _ in same_list]

        x_min, x_max = min(xs), max(xs)
        y_min, y_max = min(ys), max(ys)
        depth_min, depth_max = min(depths), max(depths)

        new_objs = []
        for name, coord, instr in same_list:
            label = self.position_label(coord, x_min, x_max, depth_min, depth_max, y_min, y_max)
            new_name = f"{name}_{label}"
            new_instr = instr.replace(name, new_name, 1)
            new_objs.append([new_name, coord, new_instr])

        return obj_list.extend(new_objs)

    def remove(self):
        pass