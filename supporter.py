from utils.level_assignment import Level
from utils.conflict import Conflict

class Supporter:
    def __init__(self):
        self.obj = []   # [name, (x,y,depth), instr]
        self.id = {}
        self.same = []
        self.assign_level = Level()
        self.conflict = Conflict()

    def id_assignment(self, info):
        """
        Args:
            info: [(instr, (x_c, y_c, depth, width, height))]
        Returns:
            dict = {obj: [id, coordinate, instr]}
        """
        for instr, coord in info:
            if "(" not in instr or ")" not in instr:
                continue

            args = instr[instr.find("(") + 1: instr.find(")")].split(",")
            args = [x.strip() for x in args]

            self.obj.append([args[0], coord, instr])
        # group by base name
        name_groups = {}
        for name, coord, instr in self.obj:
            name_groups.setdefault(name, []).append([name, coord, instr])
        self.obj.clear()
        self.same.clear()

        # only rename groups with duplicates
        for group in name_groups.values():
            if len(group) > 1:
                self.same = group
                self.obj = self.conflict.rename(self.obj, self.same)
            else:
                self.obj.extend(group)

        # assign ids
        self.id = {obj[0]: [i, obj[1], obj[2]] for i, obj in enumerate(self.obj)}
        return self.id

    def level_assignment(self, input_data):
        return self.assign_level.compute_stack_levels(input_data)

# - containable
# - safety force
# - conflict
# - neutral

arr = Supporter()
info = [
    ("pick(green_block)", (0.1, 0.3, 0.2, 0.2, 0.05)),   # left, above, shallow depth
    ("pick(green_block)", (0.8, 0.1, 0.6, 0.2, 0.05)),   # right, under, deep depth
    ("pick(red_block)", (0.8, 0.1, 0.5, 0.2, 0.05)),   # right, under, deep depth
    ("pick_and_place(yellow_block, green_bowl)", (0.8, 0.1, 0.3, 0.2, 0.05)),   # right, under, deep depth
    ("pick_and_place(blue_block, green_bowl)", (0.8, 0.2, 0.6, 0.2, 0.05)),   # right, under, deep depth
]

ids = arr.id_assignment(info)
print(ids)
