from collections import defaultdict, deque

class Topo:
    def __int__(self):
        pass

    def sort(self, Q0, edges, conflicted_removed, task):
        # remove edges touching conflicted tasks
        edges = set((u, v) for (u, v) in edges if u not in conflicted_removed and v not in conflicted_removed)

        # -------------------------
        # 4) Build graph of remaining tasks and topologically sort to get levels/execution
        # -------------------------
        remaining_nodes = [n for n in task.keys() if n not in conflicted_removed]

        # build adjacency and in-degree
        adj = defaultdict(list)
        indegree = {n: 0 for n in remaining_nodes}
        for (u, v) in edges:
            if u in indegree and v in indegree:
                adj[u].append(v)
                indegree[v] += 1

        # Kahn's algorithm with deterministic cycle-breaking (pick highest Q0)
        self.execution = []
        remaining = set(remaining_nodes)

        while remaining:
            zero_indegree = [n for n in remaining if indegree[n] == 0]
            if not zero_indegree:
                # cycle among remaining nodes: break by choosing node with highest Q0
                pick = max(remaining, key=lambda x: Q0.get(x, 0.0))
                zero_indegree = [pick]
            # deterministic ordering inside this batch: higher Q0 first
            zero_indegree_sorted = sorted(zero_indegree, key=lambda x: (-Q0.get(x, 0.0), x))
            for n in zero_indegree_sorted:
                self.execution.append(n)
                remaining.remove(n)
                for nbr in adj.get(n, []):
                    indegree[nbr] -= 1

        return self.execution