# my_team.py
# ---------------
# Licensing Information: Please do not distribute or publish solutions to this
# project. You are free to use and extend these projects for educational
# purposes. The Pacman AI projects were developed at UC Berkeley, primarily by
# John DeNero (denero@cs.berkeley.edu) and Dan Klein (klein@cs.berkeley.edu).
# For more info, see http://inst.eecs.berkeley.edu/~cs188/sp09/pacman.html

import gc
import random
import time
import traceback

from contest.capture_agents import CaptureAgent
from contest.game import Directions


#################
# Team creation #
#################

def create_team(first_index, second_index, is_red,
                first='LookaheadAgent', second='LookaheadAgent', num_training=0):
    """
    Returns the two agents of the team. Both run the same code; which one
    attacks and which one defends is decided during the game.
    """
    return [eval(first)(first_index), eval(second)(second_index)]


##########
# Agents #
##########

# Time we allow ourselves per move. The game warns at 1 s and forfeits at 3 s.
MOVE_BUDGET = 0.65
# Margin kept for work done after the search (picking the action, bookkeeping)
SAFETY_MARGIN = 0.05
SLOW_MOVE = 0.85      # a move slower than this shrinks the budget...
MIN_BUDGET = 0.25     # ...down to this at most

ATTACK = 'attack'
DEFEND = 'defend'

# Reflex policy (features and weights taken from the partner's reflex agent)
REFLEX_CARRY = 5      # food carried before heading home
DANGER_RANGE = 5      # a visible ghost this close (maze steps) puts the attacker in danger
SCARED_SAFE = 2       # ghosts scared for longer than this are harmless to the reflex policy

# Search
DEAD = -1000000
TRAPPED = -1          # shield value: in a dead end whose exit a ghost reaches first
SAFE = 0              # shield value: nothing bad found within the horizon
MAX_DEPTH = 4         # own moves looked ahead by the defender
SHIELD_DEPTH = 6      # own moves looked ahead by the attacker's safety search
SEARCH_RADIUS = 6     # visible opponents closer than this (maze steps) are simulated
SIGHT_RANGE = 5   # opponents within this Manhattan distance of any teammate are visible
SONAR_NOISE = 6   # the noisy distance is the true Manhattan distance + uniform noise in [-6, 6]


class OutOfTime(Exception):
    """Raised inside the search when the move budget is used up."""
    pass


def manhattan(a, b):
    return abs(a[0] - b[0]) + abs(a[1] - b[1])


class EnemyTracker:
    """
    Bayesian filter over the free cells for each opponent, shared by both
    agents of the team. Every turn of ours:
      1. elapse time for the opponents that moved since the last update
         (each one moves to a neighbour cell or stays, uniformly),
      2. condition on everything the current observation tells us.
    """

    def __init__(self, game_state, red, opponents):
        walls = game_state.get_walls()
        self.cells = walls.as_list(False)
        self.mid_x = walls.width // 2
        self.red = red
        self.opponents = opponents
        self.neighbours = {}
        for (x, y) in self.cells:
            nbrs = [(x, y)]
            for c in ((x + 1, y), (x - 1, y), (x, y + 1), (x, y - 1)):
                if not walls[c[0]][c[1]]:
                    nbrs.append(c)
            self.neighbours[(x, y)] = nbrs
        self.starts = {i: game_state.get_initial_agent_position(i) for i in opponents}
        self.beliefs = {i: {self.starts[i]: 1.0} for i in opponents}
        self.last_seen = {i: None for i in opponents}   # position if visible in the last update
        self.last_timeleft = game_state.data.timeleft
        self.last_food = None
        self.last_capsules = None
        # Team decisions, shared by both agents
        self.defender = None

    # ---------------------------------------------------------------- helpers

    def on_our_side(self, pos):
        return (pos[0] < self.mid_x) == self.red

    def point_mass(self, i, pos):
        self.beliefs[i] = {pos: 1.0}

    def elapse(self, i):
        new = {}
        for pos, p in self.beliefs[i].items():
            nbrs = self.neighbours[pos]
            share = p / len(nbrs)
            for n in nbrs:
                new[n] = new.get(n, 0.0) + share
        self.beliefs[i] = new

    # ---------------------------------------------------------------- update

    def update(self, agent, game_state):
        my_index = agent.index
        my_pos = game_state.get_agent_position(my_index)
        team_pos = [game_state.get_agent_position(t) for t in agent.get_team(game_state)]
        timeleft = game_state.data.timeleft

        # 1. Elapse time for every opponent that moved since the last update.
        #    The agent that moved k turns ago is (my_index - k) mod 4.
        steps = min(self.last_timeleft - timeleft, 4)
        moved = set()
        for k in range(1, steps + 1):
            j = (my_index - k) % game_state.get_num_agents()
            if j in self.beliefs and j not in moved:
                moved.add(j)
                self.elapse(j)

        # 2a. Food or capsules that vanished from our side: the opponent that
        #     moved just before us is standing there.
        food = set(agent.get_food_you_are_defending(game_state).as_list())
        capsules = set(agent.get_capsules_you_are_defending(game_state))
        just_moved = (my_index - 1) % game_state.get_num_agents()
        eaten = []
        if self.last_food is not None:
            eaten = list((self.last_food - food) | (self.last_capsules - capsules))
        self.last_food, self.last_capsules = food, capsules

        distances = game_state.get_agent_distances()
        for i in self.opponents:
            state = game_state.get_agent_state(i)
            pos = state.get_position()
            if pos is not None:
                # 2b. Visible: we know exactly where it is.
                self.point_mass(i, pos)
                self.last_seen[i] = pos
                continue

            # 2c. Seen last update close to us and now gone: it was eaten.
            prev = self.last_seen[i]
            self.last_seen[i] = None
            if prev is not None and min(manhattan(prev, t) for t in team_pos) <= SIGHT_RANGE - 2:
                self.point_mass(i, self.starts[i])
                continue

            if len(eaten) > 0 and i == just_moved:
                self.point_mass(i, min(eaten, key=lambda c: manhattan(c, my_pos)))
                continue

            # 2d. Condition on sonar, invisibility and the side of the board.
            noisy = distances[i] if distances is not None else None
            pacman = state.is_pacman

            def consistent(c):
                if any(manhattan(c, t) <= SIGHT_RANGE for t in team_pos):
                    return False
                if pacman != self.on_our_side(c):
                    return False
                if noisy is not None and abs(manhattan(c, my_pos) - noisy) > SONAR_NOISE:
                    return False
                return True

            new = {c: p for c, p in self.beliefs[i].items() if consistent(c)}
            total = sum(new.values())
            if total <= 0:
                # Our belief was wrong (e.g. it died unseen): restart from
                # every cell consistent with what we see now.
                cand = [c for c in self.cells if consistent(c)]
                if len(cand) == 0:
                    cand = [self.starts[i]]
                new = {c: 1.0 for c in cand}
                total = float(len(cand))
            self.beliefs[i] = {c: p / total for c, p in new.items()}

        self.last_timeleft = timeleft

    # ---------------------------------------------------------------- queries

    def most_likely(self, i):
        return max(self.beliefs[i].items(), key=lambda kv: kv[1])[0]

    def expected_distance(self, i, pos, dist_fn):
        return sum(p * dist_fn(pos, c) for c, p in self.beliefs[i].items())


def find_dead_ends(walls):
    """
    Cells inside dead-end corridors (and trees of them). Repeatedly removes
    cells with at most one free neighbour; what is removed is a trap. For each
    trap cell returns (exit, depth): the first cell outside the dead end and
    how many steps it takes to get there.
    """
    cells = set(walls.as_list(False))

    def nbrs(c):
        x, y = c
        return [n for n in ((x + 1, y), (x - 1, y), (x, y + 1), (x, y - 1)) if n in cells]

    degree = {c: len(nbrs(c)) for c in cells}
    removed = set()
    stack = [c for c in cells if degree[c] <= 1]
    while stack:
        c = stack.pop()
        if c in removed:
            continue
        removed.add(c)
        for n in nbrs(c):
            if n not in removed:
                degree[n] -= 1
                if degree[n] <= 1:
                    stack.append(n)
    if len(removed) == len(cells):
        return {}  # the whole maze is a tree: no useful notion of trap

    # Multi-source BFS from the core into the removed cells
    traps = {}
    frontier = []
    for c in removed:
        for n in nbrs(c):
            if n not in removed:
                traps[c] = (n, 1)
                frontier.append(c)
                break
    while frontier:
        nxt = []
        for c in frontier:
            ex, d = traps[c]
            for n in nbrs(c):
                if n in removed and n not in traps:
                    traps[n] = (ex, d + 1)
                    nxt.append(n)
        frontier = nxt
    return traps


# Shared state per team colour (both agents of a team live in the same process)
TEAM_TRACKERS = {}



class LookaheadAgent(CaptureAgent):
    """
    Agent that looks a few moves ahead with alpha-beta search.
    Every choose_action is timed and protected by a fallback legal action.
    """

    def __init__(self, index, time_for_computing=.1):
        super().__init__(index, time_for_computing)
        self.start = None
        self.deadline = None
        self.budget = MOVE_BUDGET
        self.role = ATTACK
        self.border = []          # our cells next to the middle line
        self.entries = []         # their cells next to the middle line
        self.dist_home = {}
        self.mid_x = 0
        self.tracker = None
        # Per-turn decisions (prepare_turn)
        self.defend_target = None
        self.entry = None
        self.returning = False
        self.in_danger = False
        self.traps = {}
        self.both_attack = False
        self.mid_y = 0
        # Search bookkeeping
        self.root_dist_start = 0
        self.search_players = [index]
        self.leaf_eval = None
        self.last_depth = 0

    # ------------------------------------------------------------------ setup

    def register_initial_state(self, game_state):
        CaptureAgent.register_initial_state(self, game_state)
        self.start = game_state.get_agent_position(self.index)

        walls = game_state.get_walls()
        self.mid_x = walls.width // 2
        border_x = self.mid_x - 1 if self.red else self.mid_x
        entry_x = self.mid_x if self.red else self.mid_x - 1
        self.border = [(border_x, y) for y in range(walls.height) if not walls[border_x][y]]
        self.entries = [(entry_x, y) for y in range(walls.height)
                        if not walls[entry_x][y] and not walls[border_x][y]]

        # Steps from every free cell back to our side
        self.dist_home = {}
        for cell in walls.as_list(False):
            self.dist_home[cell] = min(self.get_maze_distance(cell, b) for b in self.border)

        self.traps = find_dead_ends(walls)

        # One tracker per team and game, shared by both agents
        tracker = TEAM_TRACKERS.get(self.red)
        if tracker is None or self.index in tracker.registered:
            tracker = EnemyTracker(game_state, self.red, self.get_opponents(game_state))
            tracker.registered = set()
            tracker.home_dist = self.own_side_distances(walls)
            TEAM_TRACKERS[self.red] = tracker
        tracker.registered.add(self.index)
        self.tracker = tracker

        self.defend_target = None
        self.entry = None
        self.returning = False
        self.in_danger = False
        self.budget = MOVE_BUDGET

        # Start with the first agent attacking; roles change during the game
        team = sorted(self.get_team(game_state))
        self.role = ATTACK if self.index == team[0] else DEFEND
        self.mid_y = walls.height / 2.0

        # Everything built so far lives for the whole game: keep it out of
        # the garbage collector's way so collections stay short
        gc.collect()
        gc.freeze()

    def own_side_distances(self, walls):
        """Steps between any two cells of our side without leaving it (BFS from each)."""
        home = set(c for c in walls.as_list(False) if (c[0] < self.mid_x) == self.red)
        dist = {}
        for source in home:
            dist[(source, source)] = 0
            frontier = [source]
            d = 0
            while frontier:
                d += 1
                nxt = []
                for (x, y) in frontier:
                    for c in ((x + 1, y), (x - 1, y), (x, y + 1), (x, y - 1)):
                        if c in home and (source, c) not in dist:
                            dist[(source, c)] = d
                            nxt.append(c)
                frontier = nxt
        return dist

    def home_distance(self, a, b):
        """Steps from a to b without leaving our side; maze distance if there is no such path."""
        d = self.tracker.home_dist.get((a, b))
        return d if d is not None else self.get_maze_distance(a, b)

    # ------------------------------------------------------------- main loop

    def choose_action(self, game_state):
        start_time = time.time()
        self.deadline = start_time + self.budget - SAFETY_MARGIN
        actions = game_state.get_legal_actions(self.index)
        # The base class stores every observation (deep copies of the state);
        # we only need the last ones, and a long history makes GC pauses longer
        if len(self.observation_history) > 2:
            del self.observation_history[:-2]
        try:
            self.tracker.update(self, game_state)
            self.assign_roles(game_state)
            self.prepare_turn(game_state)
            action = self.pick_action(game_state, actions)
            if action not in actions:
                action = self.fallback_action(actions)
        except Exception:
            traceback.print_exc()
            action = self.fallback_action(actions)
        # A slow move means the machine is loaded: search less from now on,
        # since three moves over 1 s lose the game
        if time.time() - start_time > SLOW_MOVE:
            self.budget = max(MIN_BUDGET, self.budget * 0.6)
        return action

    def fallback_action(self, actions):
        """Any legal move, preferring not to stand still."""
        moves = [a for a in actions if a != Directions.STOP]
        if len(moves) == 0:
            return Directions.STOP
        return random.choice(moves)

    # ------------------------------------------------------------- team roles

    def assign_roles(self, game_state):
        """
        Decides how many of us defend from the score, the time left and the
        invaders, and which agent does it. Both agents run this on their own
        turn; the chosen defender is shared so they agree and do not swap
        roles back and forth.
        """
        team = self.get_team(game_state)
        shared = self.tracker
        score = self.get_score(game_state)
        moves_left = game_state.data.timeleft // 4
        invaders = [i for i in self.get_opponents(game_state) if game_state.get_agent_state(i).is_pacman]

        if score > 0 and moves_left <= 100:
            n_defenders = 2          # protect the lead
        elif len(invaders) == 2 and score >= 0:
            n_defenders = 2
        elif len(invaders) >= 1:
            n_defenders = 1
        elif score < 0 and moves_left <= 75:
            n_defenders = 0          # losing near the end and nobody invading: all in
        else:
            n_defenders = 1

        # An agent bringing food home keeps attacking until it is home
        def busy(a):
            st = game_state.get_agent_state(a)
            return st.is_pacman and st.num_carrying > 0

        roles = {}
        if n_defenders == 0:
            roles = {a: ATTACK for a in team}
        elif n_defenders == 2:
            roles = {a: (ATTACK if busy(a) else DEFEND) for a in team}
        else:
            if len(invaders) > 0:
                spots = [self.opponent_estimate(game_state, i) for i in invaders]
            else:
                spots = [self.patrol_point(game_state)]
            candidates = [a for a in team if not busy(a)] or team

            def cost(a):
                pos = game_state.get_agent_position(a)
                c = min(self.get_maze_distance(pos, sp) for sp in spots)
                return c - (4 if a == shared.defender else 0)
            defender = min(candidates, key=cost)
            roles = {a: (DEFEND if a == defender else ATTACK) for a in team}
        shared.defender = next((a for a in team if roles[a] == DEFEND), None)
        self.role = roles[self.index]
        self.both_attack = all(r == ATTACK for r in roles.values())

    # ------------------------------------------------------ per-turn planning

    def opponent_estimate(self, game_state, i):
        """Exact position if visible, otherwise the most likely cell."""
        pos = game_state.get_agent_position(i)
        return pos if pos is not None else self.tracker.most_likely(i)

    def prepare_turn(self, game_state):
        """Per-turn decisions that do not depend on the action being scored."""
        my_pos = game_state.get_agent_position(self.index)
        self.root_dist_start = self.get_maze_distance(my_pos, self.start)
        if self.role == ATTACK:
            self.plan_attack(game_state)
        else:
            self.plan_defense(game_state)

    def dangerous_ghosts(self, game_state):
        """Positions of the visible enemy ghosts that are able to eat us."""
        ghosts = []
        for i in self.get_opponents(game_state):
            st = game_state.get_agent_state(i)
            pos = st.get_position()
            if pos is not None and not st.is_pacman and st.scared_timer <= SCARED_SAFE:
                ghosts.append(pos)
        return ghosts

    def plan_attack(self, game_state):
        """Mode of the reflex attacker: whether to go home and where to cross."""
        my_state = game_state.get_agent_state(self.index)
        my_pos = my_state.get_position()
        carrying = my_state.num_carrying
        food_left = len(self.get_food(game_state).as_list())
        moves_left = game_state.data.timeleft // 4

        ghosts = self.dangerous_ghosts(game_state)
        self.in_danger = any(self.get_maze_distance(my_pos, g) <= DANGER_RANGE for g in ghosts)

        # Go home with enough food, when food is almost gone, when time is
        # running out, or when a ghost is close and we would lose what we carry
        self.returning = (carrying >= REFLEX_CARRY
                          or food_left <= 2
                          or (carrying > 0 and moves_left <= self.dist_home[my_pos] + 5)
                          or (carrying > 0 and self.in_danger))

        # If a ghost guards the way in, head for the crossing farthest from it
        if my_state.is_pacman:
            self.entry = None
        elif self.in_danger:
            self.entry = max(self.entries,
                             key=lambda e: min(self.get_maze_distance(e, g) for g in ghosts))

    def plan_defense(self, game_state):
        my_pos = game_state.get_agent_position(self.index)
        invaders = [i for i in self.get_opponents(game_state) if game_state.get_agent_state(i).is_pacman]
        if len(invaders) > 0:
            est = {i: self.opponent_estimate(game_state, i) for i in invaders}
            i = min(invaders, key=lambda j: self.get_maze_distance(my_pos, est[j]))
            pos = est[i]
            escape = min(self.border, key=lambda b: self.get_maze_distance(pos, b))
            carrying = game_state.get_agent_state(i).num_carrying
            if game_state.get_agent_state(self.index).scared_timer > 0:
                # We cannot eat it now: wait where it has to go out
                self.defend_target = escape
            elif game_state.get_agent_position(i) is None and carrying >= 2 \
                    and self.get_maze_distance(my_pos, pos) >= self.get_maze_distance(pos, escape):
                # It will head home soon and we cannot catch it from behind: cut it off
                self.defend_target = escape
            else:
                self.defend_target = pos
        else:
            self.defend_target = self.patrol_point(game_state)

    def patrol_point(self, game_state):
        """Border cell closest overall to the food we defend."""
        food = self.get_food_you_are_defending(game_state).as_list()
        if len(food) == 0:
            return self.border[len(self.border) // 2]
        return min(self.border, key=lambda b: sum(self.get_maze_distance(b, f) for f in food))

    # ---------------------------------------------------------- action choice

    def pick_action(self, game_state, actions):
        if self.role == ATTACK:
            return self.attack_action(game_state, actions)
        return self.defense_action(game_state, actions)

    def attack_action(self, game_state, actions):
        """
        Reflex policy, shielded by search: when an enemy ghost is visible and
        close, alpha-beta finds the worst case (eaten / trapped / safe) of
        every action and the reflex policy only picks among the safest ones.
        """
        my_pos = game_state.get_agent_position(self.index)
        threats = []
        for i in self.get_opponents(game_state):
            st = game_state.get_agent_state(i)
            pos = st.get_position()
            if pos is None or st.is_pacman or st.scared_timer > SHIELD_DEPTH + 1:
                continue
            if self.get_maze_distance(my_pos, pos) <= SEARCH_RADIUS:
                threats.append(i)

        allowed = actions
        self.last_depth = 0
        if len(threats) > 0:
            safety = self.shield(game_state, actions, threats)
            if safety is not None:
                best = max(safety.values())
                if best > DEAD:  # if every action loses, let the reflex decide
                    allowed = [a for a in actions if safety[a] > best - 0.5]
        return self.best_reflex(game_state, allowed, self.attack_features, self.attack_weights())

    def defense_action(self, game_state, actions):
        """Alpha-beta against close visible invaders, reflex policy otherwise."""
        my_pos = game_state.get_agent_position(self.index)
        near = [i for i in self.get_opponents(game_state)
                if game_state.get_agent_state(i).is_pacman
                and game_state.get_agent_position(i) is not None
                and self.get_maze_distance(my_pos, game_state.get_agent_position(i)) <= SEARCH_RADIUS]
        self.last_depth = 0
        if len(near) > 0:
            action = self.defense_search(game_state, actions, near)
            if action is not None:
                return action
        return self.best_reflex(game_state, actions, self.defense_features, DEFENSE_WEIGHTS)

    # ----------------------------------------------------------- reflex policy

    def best_reflex(self, game_state, actions, features_fn, weights):
        values = [self.reflex_value(game_state, a, features_fn, weights) for a in actions]
        best = max(values)
        return random.choice([a for a, v in zip(actions, values) if v == best])

    def reflex_value(self, game_state, action, features_fn, weights):
        """Weighted features of the successor, minus a cost for stopping and turning back."""
        succ = game_state.generate_successor(self.index, action)
        my_pos = succ.get_agent_position(self.index)
        if my_pos == self.start and self.root_dist_start > 5:
            value = -100000  # back at the start from far away: we were eaten
        else:
            features = features_fn(succ)
            value = sum(weights.get(k, 0) * v for k, v in features.items())
        if action == Directions.STOP:
            value -= 100
        rev = Directions.REVERSE[game_state.get_agent_state(self.index).configuration.direction]
        if action == rev:
            value -= 2
        return value

    def food_goal(self, food):
        """With two attackers, each one goes for its own half of the food."""
        if not self.both_attack:
            return food
        lower = min(self.tracker.registered) == self.index
        return [f for f in food if (f[1] < self.mid_y) == lower] or food

    def attack_features(self, game_state):
        features = {}
        my_state = game_state.get_agent_state(self.index)
        my_pos = my_state.get_position()
        food = self.get_food(game_state).as_list()

        features['score'] = self.get_score(game_state)
        features['food_left'] = len(food)
        goal = self.food_goal(food)
        if len(goal) > 0:
            features['dist_food'] = min(self.get_maze_distance(my_pos, f) for f in goal)
        features['dist_home'] = self.dist_home[my_pos]

        # Stay away from ghosts that can eat us
        if my_state.is_pacman:
            for ghost in self.dangerous_ghosts(game_state):
                d = self.get_maze_distance(my_pos, ghost)
                if d <= 1:
                    features['ghost_adjacent'] = features.get('ghost_adjacent', 0) + 1
                if d <= DANGER_RANGE:
                    features['ghost_near'] = features.get('ghost_near', 0) + DANGER_RANGE + 1 - d

        # With a ghost nearby, a power capsule is worth going for
        if self.in_danger:
            capsules = self.get_capsules(game_state)
            features['capsules_left'] = len(capsules)
            if len(capsules) > 0:
                features['dist_capsule'] = min(self.get_maze_distance(my_pos, c) for c in capsules)
        if self.entry is not None:
            features['dist_entry'] = self.get_maze_distance(my_pos, self.entry)
        return features

    def attack_weights(self):
        # The mode is fixed for the whole turn, so all actions use the same weights
        if self.returning:
            return RETURN_WEIGHTS
        return ATTACK_WEIGHTS

    def defense_features(self, game_state):
        features = {}
        my_state = game_state.get_agent_state(self.index)
        my_pos = my_state.get_position()
        features['on_defense'] = 0 if my_state.is_pacman else 1

        invaders = []
        for i in self.get_opponents(game_state):
            st = game_state.get_agent_state(i)
            if st.is_pacman and st.get_position() is not None:
                invaders.append(st.get_position())
        features['num_invaders'] = len(invaders)
        if len(invaders) > 0:
            d = min(self.home_distance(my_pos, p) for p in invaders)
            if my_state.scared_timer > 0:
                # While scared we cannot eat them, so keep 3 steps away
                features['scared_gap'] = abs(d - 3)
            else:
                features['invader_distance'] = d
        elif self.defend_target is not None:
            # Hidden invader (filter estimate or cut-off point) or patrol point
            features['target_distance'] = self.home_distance(my_pos, self.defend_target)
        return features

    # ------------------------------------------------------------------ search

    def shield(self, game_state, actions, threats):
        """
        Iterative-deepening alpha-beta over us and the threatening ghosts with
        a three-valued evaluation (DEAD / TRAPPED / SAFE). Returns the value
        of every action at the deepest completed depth; values below the best
        one may be upper bounds, which is enough to veto them.
        """
        self.search_players = [self.index] + threats
        self.leaf_eval = self.safety_value
        order = list(actions)
        random.shuffle(order)
        safety = None
        for depth in range(1, SHIELD_DEPTH + 1):
            try:
                values = {}
                best = DEAD
                for a in order:
                    succ = game_state.generate_successor(self.index, a)
                    v = self.alphabeta(succ, depth, 1, best - 0.5, SAFE)
                    values[a] = v
                    best = max(best, v)
            except OutOfTime:
                break
            safety = values
            self.last_depth = depth
            order.sort(key=lambda a: -values[a])
            if time.time() > self.deadline:
                break
        return safety

    def defense_search(self, game_state, actions, invaders):
        """
        Iterative-deepening minimax with alpha-beta pruning against the close
        visible invaders. Each completed depth gives a best action; when the
        time budget runs out in the middle of a depth we keep the one from the
        last completed depth (None if not even depth 1 finished).
        """
        self.search_players = [self.index] + invaders
        self.leaf_eval = self.evaluate_defense
        moves = [a for a in actions if a != Directions.STOP] or actions
        rev = Directions.REVERSE[game_state.get_agent_state(self.index).configuration.direction]
        best_action = None
        order = list(moves)
        random.shuffle(order)
        for depth in range(1, MAX_DEPTH + 1):
            try:
                values = {}
                alpha = -float('inf')
                for a in order:
                    succ = game_state.generate_successor(self.index, a)
                    v = self.alphabeta(succ, depth, 1, alpha, float('inf'))
                    if a == rev:
                        v -= 1
                    values[a] = v
                    alpha = max(alpha, v)
            except OutOfTime:
                break
            best_v = max(values.values())
            best_action = random.choice([a for a in order if values[a] == best_v])
            self.last_depth = depth
            # Search the best move first next time: better pruning
            order.sort(key=lambda a: -values[a])
            if time.time() > self.deadline:
                break
        return best_action

    def alphabeta(self, state, depth, turn, alpha, beta):
        """turn indexes self.search_players; depth counts our own moves left."""
        if time.time() > self.deadline:
            raise OutOfTime()
        if turn == len(self.search_players):
            turn = 0
            depth -= 1
        if depth == 0 or state.is_over():
            return self.leaf_eval(state)
        if turn == 0 and self.is_dead(state):
            return self.leaf_eval(state)
        agent = self.search_players[turn]
        actions = state.get_legal_actions(agent)
        if turn == 0:
            value = -float('inf')
            for a in actions:
                value = max(value, self.alphabeta(state.generate_successor(agent, a), depth, turn + 1, alpha, beta))
                if value >= beta:
                    return value
                alpha = max(alpha, value)
            return value
        value = float('inf')
        for a in actions:
            value = min(value, self.alphabeta(state.generate_successor(agent, a), depth, turn + 1, alpha, beta))
            if value <= alpha:
                return value
            beta = min(beta, value)
        return value

    def is_dead(self, state):
        """We are back at our start without having been near it: we were eaten."""
        return state.get_agent_position(self.index) == self.start and self.root_dist_start > 2

    # -------------------------------------------------------------- evaluation

    def on_our_side(self, pos):
        return (pos[0] < self.mid_x) == self.red

    def trapped(self, my_pos, ghost_pos):
        """In a dead end whose exit the ghost reaches no later than we do."""
        if my_pos not in self.traps:
            return False
        ex, depth = self.traps[my_pos]
        return self.get_maze_distance(ghost_pos, ex) <= depth + 1

    def safety_value(self, state):
        """Shield evaluation: eaten, stuck in a dead end a ghost can close, or fine."""
        if self.is_dead(state):
            return DEAD
        my_pos = state.get_agent_position(self.index)
        if self.on_our_side(my_pos) or my_pos not in self.traps:
            return SAFE
        for i in self.search_players[1:]:
            st = state.get_agent_state(i)
            pos = st.get_position()
            if pos is None or st.is_pacman:
                continue
            if st.scared_timer > self.traps[my_pos][1] + 1:
                continue  # still scared when we get out
            if self.trapped(my_pos, pos):
                return TRAPPED
        return SAFE

    def evaluate_defense(self, game_state):
        if self.is_dead(game_state):
            return DEAD
        my_state = game_state.get_agent_state(self.index)
        my_pos = my_state.get_position()
        value = 0
        if not self.on_our_side(my_pos):
            value -= 2000
        invaders = []
        for i in self.get_opponents(game_state):
            st = game_state.get_agent_state(i)
            if st.is_pacman and st.get_position() is not None:
                invaders.append(st.get_position())
        value -= 1000 * len(invaders)
        if len(invaders) > 0:
            d = min(self.home_distance(my_pos, p) for p in invaders)
            if my_state.scared_timer > 0:
                # Scared: it can eat us, so stay out of reach but nearby
                value -= 30 * abs(d - 3)
                if d <= 2:
                    value -= 500
            else:
                value -= 30 * d
        if self.defend_target is not None:
            value -= 10 * self.home_distance(my_pos, self.defend_target)
        return value


# Weights of the reflex policy (from the partner's reflex agent)
ATTACK_WEIGHTS = {'score': 100, 'food_left': -100, 'dist_food': -2,
                  'ghost_adjacent': -1000, 'ghost_near': -10,
                  'capsules_left': -200, 'dist_capsule': -3,
                  'dist_entry': -5}
RETURN_WEIGHTS = {'score': 100, 'food_left': -20, 'dist_home': -10,
                  'ghost_adjacent': -1000, 'ghost_near': -20, 'capsules_left': -200,
                  'dist_entry': -5}
DEFENSE_WEIGHTS = {'on_defense': 100, 'num_invaders': -1000, 'invader_distance': -10,
                   'scared_gap': -10, 'target_distance': -5}
