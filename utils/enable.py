from agent.DQN import QNetwork, Critic
from collections import defaultdict, deque

class Arrange:
    def __int__(self):
        self.threshold = 0.05     # if delta > threshold => conflict (remove lower-Q task)
        self.neg_threshold = -self.threshold  # if delta < -threshold => enabling (edge j -> t)
        self.neutral_eps = 1e-6   # exact-equal tolerance (you can widen if Q noisy)
    
    def task_quality(self, task):
        # -------------------------
        # 1) precompute baseline self.Q0 for each task (use provided Q_value if available)
        # -------------------------
        self.Q0 = {}
        for tid, vals in task.items():
            q_provided = vals[0]
            s0 = vals[1]
            if q_provided is not None:
                self.Q0[tid] = float(q_provided)
            else:
                action_for_tid = QNetwork(tid, s0)
                self.Q0[tid] = float(Critic(s0, action_for_tid))
    
        # -------------------------
        # 2) compute delta_task matrix:
        #    delta_task[t][j] = self.Q0[t] - Q( S_after_j, action_for_t_in_S_after_j )
        #    following your original formula
        # -------------------------
        delta_task = {t: {} for t in task.keys()}
        
        for t in task.keys():
            for j in task.keys():
                # skip self if you prefer; we keep it but won't use self-self.edges later
                S_after_j = task[j][2]
                action_t_in_S_after_j = QNetwork(t, S_after_j)
                Q_t_after_j = float(Critic(S_after_j, action_t_in_S_after_j))
                delta = self.Q0[t] - Q_t_after_j
                delta_task[t][j] = delta
        
        # -------------------------
        # 3) classify pairwise relationships into:
        #    - conflicts (delta > threshold) => remove the lower-Q task - (object conflict)
        #    - enabling (delta < -threshold) => edge j->t (j enables t) - (box opening ~ button pressing or object occlusion)
        #    - enabling - (human guidance)
        #    - neutral otherwise => both kept, ordered by Q value
        # -------------------------
        self.conflicted_removed = set()
        self.edges = set()   # (parent, child) where parent enables child
        self.neutrals = set()  # tasks that are neutral with others (not necessary but kept)
        
        # iterate pairs
        for t in task.keys():
            for j in task.keys():
                if t == j:
                    continue
                d = delta_task[t][j]
                if d > self.threshold:
                    # conflict: doing j reduces the desirability of t => they conflict
                    # remove the lower baseline-Q task (you specified "remove the smaller ones")
                    if self.Q0[t] >= self.Q0[j]:
                        loser = j
                    else:
                        loser = t
                    self.conflicted_removed.add(loser)
                elif d < self.neg_threshold:
                    # enabling: doing j first makes t more desirable => edge j -> t
                    self.edges.add((j, t))
                else:
                    # neutral-ish: keep them both (no edge)
                    self.neutrals.add(t)
                    self.neutrals.add(j)