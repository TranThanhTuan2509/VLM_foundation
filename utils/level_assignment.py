from typing import Dict, List, Tuple, Any
import math

class Level:
    def __int__(self, shrink_factor=0.85, min_overlap_frac=0.15, sample_count=3, gap_frac=0.25):
        """
        Robust stacking detection tolerant to bbox overestimation (~1-3cm).
        objects: dict key -> [id, {'x','y','w','h'}, instruction]
        coordinate normalized (center-based): x,y,w,h in [0,1]. y grows downward.
        shrink_factor: fraction to shrink bbox to get inner core (0.0-1.0). <1 shrinks.
        min_overlap_frac: minimal horizontal overlap fraction (relative to min width).
        gap_frac: allowed vertical gap as fraction of average object height.
        """
        self.shrink_factor = shrink_factor
        self.min_overlap_frac = min_overlap_frac
        self.sample_count = sample_count
        self.gap_frac = gap_frac

    def compute_stack_levels(self, objects: Dict[int, List[Any]],
                             downward_max_gap_abs=0.05,
                             intersection_tol=0.0):
        """
        Args:
            downward_max_gap_abs: absolute fallback gap (normalized units) allowed.
            intersection_tol: intersection tolerant
        Returns:
            dict: {obj: [id, level, parents, childs]}
        """
        # Convert to corner format and compute inner core
        boxes = {}
        for k, v in objects.items():
            obj_id, c, *_ = v
            x_c, y_c, w, h = c['x'], c['y'], c['w'], c['h']
            x1 = x_c - w / 2.0
            x2 = x_c + w / 2.0
            y1 = y_c - h / 2.0  # top
            y2 = y_c + h / 2.0  # bottom

            # inner (shrunk) box used as ray origin region
            inner_w = max(1e-6, w * self.shrink_factor)
            inner_h = max(1e-6, h * self.shrink_factor)
            inner_x1 = x_c - inner_w / 2.0
            inner_x2 = x_c + inner_w / 2.0
            inner_y1 = y_c - inner_h / 2.0
            inner_y2 = y_c + inner_h / 2.0

            boxes[k] = {
                'id': obj_id, 'x_c': x_c, 'y_c': y_c, 'w': w, 'h': h,
                'x1': x1, 'x2': x2, 'y1': y1, 'y2': y2,
                'ix1': inner_x1, 'ix2': inner_x2, 'iy1': inner_y1, 'iy2': inner_y2
            }

        # helper: check if xpos is inside horizontal span with tol
        def x_in_box(xpos, box, use_inner=False):
            if use_inner:
                return (xpos >= box['ix1'] - intersection_tol) and (xpos <= box['ix2'] + intersection_tol)
            else:
                return (xpos >= box['x1'] - intersection_tol) and (xpos <= box['x2'] + intersection_tol)

        # generate sample x positions across the inner core width (uniform)
        def sample_x_positions(box, n=3):
            if n == 1:
                return [box['x_c']]
            xs = []
            span = box['ix2'] - box['ix1']
            for i in range(n):
                # evenly spaced inside inner box: avoid exact edges
                frac = (i + 0.5) / n
                xs.append(box['ix1'] + frac * span)
            return xs

        edges = {k: set() for k in boxes}
        predecessors = {k: set() for k in boxes}

        # Build edges using downward rays from inner core sample x positions
        for a, box_a in boxes.items():
            xpos_list = sample_x_positions(box_a, self.sample_count)
            for xpos in xpos_list:
                for b, box_b in boxes.items():
                    if a == b:
                        continue
                    # quick horizontal filter: does this xpos fall inside the target box full width?
                    if not x_in_box(xpos, box_b, use_inner=False):
                        continue

                    # compute horizontal overlap between the *full* footprints of A and B
                    overlap = min(box_a['x2'], box_b['x2']) - max(box_a['x1'], box_b['x1'])
                    if overlap <= 0:
                        continue
                    # fraction relative to the smaller width (conservative)
                    min_width = min(box_a['w'], box_b['w'])
                    overlap_frac_actual = overlap / (min_width + 1e-9)

                    if overlap_frac_actual < self.min_overlap_frac:
                        # too small overlap -> likely a grazing hit from oversized bbox; skip
                        continue

                    # require that B is below A (B.top is below or near A.bottom)
                    if box_b['y1'] + 1e-9 <= box_a['y2']:
                        gap = box_b['y1'] - box_a['y2']  # can be negative for overlap
                        # adaptive allowed gap based on object heights
                        avg_h = 0.5 * (box_a['h'] + box_b['h'])
                        allowed_gap = max(downward_max_gap_abs, self.gap_frac * avg_h)
                        if gap <= allowed_gap:
                            edges[a].add(b)
                            predecessors[b].add(a)
                            # we allow multiple edges from different sample x's; duplicates are handled by sets

        # levels: nodes with no predecessors -> level 0, else max(pred)+1
        levels = {k: None for k in boxes}
        for k in boxes:
            if not predecessors[k]:
                levels[k] = 0

        N = len(boxes)
        for _ in range(N):
            changed = False
            for node in boxes:
                pred_levels = [levels[p] for p in predecessors[node] if levels[p] is not None]
                if pred_levels:
                    new_level = max(pred_levels) + 1
                    if levels[node] is None or new_level > levels[node]:
                        levels[node] = new_level
                        changed = True
            if not changed:
                break

        # fallback assignment
        for node in boxes:
            if levels[node] is None:
                pred_levels = [levels[p] for p in predecessors[node] if levels[p] is not None]
                if pred_levels:
                    levels[node] = max(pred_levels) + 1
                else:
                    levels[node] = 0

        # format result: key -> [id, level, supporter(s), children]
        result = {}
        for k in boxes:
            supp = sorted([boxes[p]['id'] for p in predecessors[k]]) if predecessors[k] else None
            childs = sorted([boxes[c]['id'] for c in edges[k]]) if edges[k] else None
            if isinstance(supp, list) and len(supp) == 1:
                supp_val = supp[0]
            else:
                supp_val = supp
            result[k] = [boxes[k]['id'], int(levels[k]), supp_val, childs]

        return result


# Run the provided example
# input_data = {
#     1: [0, {'x': 0.3, 'y': 0.025, 'w': 0.6, 'h': 0.05}, "stack"],
#     2: [1, {'x': 0.6, 'y': 0.0625, 'w': 0.6, 'h': 0.025}, "stack"],
#     3: [2, {'x': 1, 'y': 0.05, 'w': 0.2, 'h': 0.1}, "stack"],
#     # 4: [3, {'x': 0.4, 'y': 0.025, 'w': 0.6, 'h': 0.05}, "stack"],
#     # 5: [4, {'x': 0.4, 'y': 0.1, 'w': 0.2, 'h': 0.1}, "stack"],
#     # 6: [5, {'x': 0.6, 'y': 0.075, 'w': 0.2, 'h': 0.05}, "stack"],
#     # 7: [6, {'x': 0.8, 'y': 0.025, 'w': 0.2, 'h': 0.05}, "stack"],
# }
#
# out = compute_stack_levels(input_data)
# for k, v in out.items():
#     print(f"object {k}: {v}")
# for k in sorted(out):
#     print(f"id {k}: level={out[k][0]}, supporters={out[k][1]}, children={out[k][2]}")
