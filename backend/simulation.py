"""
Traffic Negotiation v5 — Real-world applicable intersection system.
Fixes: no overlap, left/right/u-turn arcs, distinct emergency vehicles.
"""

import random, math, uuid
from typing import List, Set, Dict

CANVAS_W = CANVAS_H = 600
INTERSECTION_START = 250 / 600
INTERSECTION_END   = 350 / 600

BRAKE_START   = INTERSECTION_START - 0.065
STOP_PROGRESS = INTERSECTION_START - 0.012

ENV_FACTORS = {"normal": 1.0, "rain": 0.60, "fog": 0.45}

ACTION_GRANT_NS = 0
ACTION_GRANT_EW = 1

BASE_SPEED      = 0.009
MIN_SPAWN_GAP   = 0.28
CLEARING_STEPS  = 5
MIN_PHASE_STEPS = 16

TURN_TABLE = {
    'N': {'straight': 'N', 'right': 'E', 'left': 'W', 'uturn': 'S'},
    'S': {'straight': 'S', 'right': 'W', 'left': 'E', 'uturn': 'N'},
    'E': {'straight': 'E', 'right': 'S', 'left': 'N', 'uturn': 'W'},
    'W': {'straight': 'W', 'right': 'N', 'left': 'S', 'uturn': 'E'},
}
TURN_WEIGHTS = {'straight': 0.58, 'right': 0.20, 'left': 0.17, 'uturn': 0.05}
INT_MID = (INTERSECTION_START + INTERSECTION_END) / 2

VEHICLE_TYPES: Dict[str, dict] = {
    "car":        {"speed": 1.00, "px_w": 20, "px_h": 32, "priority": 1, "spawn_w": 0.58},
    "motorcycle": {"speed": 1.25, "px_w": 11, "px_h": 22, "priority": 1, "spawn_w": 0.20},
    "truck":      {"speed": 0.65, "px_w": 26, "px_h": 42, "priority": 1, "spawn_w": 0.15},
    "ambulance":  {"speed": 1.20, "px_w": 22, "px_h": 36, "priority": 3, "spawn_w": 0.07},
}

TRAFFIC_BANDS = [
    (0,    300,  90),
    (300,  600,  45),
    (600,  900,  85),
    (900,  1200, 40),
    (1200, 9999, 80),
]

SIM_MINUTES_PER_STEP = 0.25

# Safe gap between vehicles (in progress units)
SAFE_GAP_PX = 10  # pixels bumper-to-bumper


class Vehicle:
    def __init__(self, direction: str, vtype: str = "car", seq: int = 0):
        cfg = VEHICLE_TYPES[vtype]
        self.id          = str(uuid.uuid4())[:8]
        self.direction   = direction
        self.group       = 'NS' if direction in ('N', 'S') else 'EW'
        self.vtype       = vtype
        self.is_priority = cfg["priority"] == 3
        self.px_w        = cfg["px_w"]
        self.px_h        = cfg["px_h"]
        self.progress    = 0.0
        self.speed       = 0.0
        self.base_speed  = BASE_SPEED * cfg["speed"]
        self.wait_time   = 0
        self.crossed     = False
        self.collided    = False
        self.cleared     = False
        self.seq         = seq
        self.turn_intent = 'straight'
        self.turned      = False
        # Arc turn state
        self.arc_progress = 0.0   # 0→1 through intersection arc
        self.arc_x = 0.0
        self.arc_y = 0.0
        self.arc_angle = 0.0      # visual rotation during arc
        self.in_arc    = False    # currently executing arc turn
        # Unique color index for variety
        self.color_seed = random.randint(0, 7)

    @property
    def in_intersection(self):
        if self.in_arc:
            return True
        return INTERSECTION_START <= self.progress <= INTERSECTION_END

    @property
    def approaching(self):
        return self.progress < INTERSECTION_START and not self.in_arc

    @property
    def exited(self):
        if self.in_arc:
            return self.arc_progress >= 1.0
        return self.progress > INTERSECTION_END

    @property
    def at_stop_line(self):
        return STOP_PROGRESS <= self.progress < INTERSECTION_START

    def get_xy(self):
        if self.in_arc:
            return (self.arc_x, self.arc_y)
        p = self.progress
        if   self.direction == 'N': return (275.0,       p * 600)
        elif self.direction == 'S': return (325.0, (1-p) * 600)
        elif self.direction == 'E': return ((1-p) * 600, 275.0)
        else:                        return (p * 600,     325.0)

    def to_dict(self):
        x, y = self.get_xy()
        spd_ratio = self.speed / self.base_speed if self.base_speed > 0 else 0
        action = 0 if spd_ratio < 0.05 else (1 if spd_ratio < 0.75 else 2)
        return {
            "id": self.id, "direction": self.direction, "vtype": self.vtype,
            "progress": round(self.progress, 4), "speed": round(self.speed, 5),
            "action": action, "is_priority": self.is_priority,
            "in_intersection": self.in_intersection, "collided": self.collided,
            "cleared": self.cleared, "x": round(x, 2), "y": round(y, 2),
            "px_w": self.px_w, "px_h": self.px_h,
            "turn_intent": self.turn_intent, "turned": self.turned,
            "in_arc": self.in_arc, "arc_angle": round(self.arc_angle, 3),
            "color_seed": self.color_seed,
        }


class TrafficSimulation:
    def __init__(self):
        self.vehicles:             List[Vehicle] = []
        self.environment           = "normal"
        self.step_count            = 0
        self.collision_count       = 0
        self.near_miss_count       = 0
        self.successful_crossings  = 0
        self._spawn_counters       = {d: 0 for d in "NSEW"}
        self._seq                  = 0
        self.right_of_way          = 'NS'
        self.phase_step_count      = 0
        self.clearing_steps        = 0
        self.queue_lengths         = {'N': 0, 'S': 0, 'E': 0, 'W': 0}
        self.crossings_this_window = 0
        self.throughput_rate       = 0.0
        self._window_start         = 0
        self.total_wait_steps      = 0
        self.avg_wait_time         = 0.0
        self.congestion            = {'NS': 0.0, 'EW': 0.0}
        self.sim_time_minutes      = 420
        self.emergency_active      = False
        self._seen_pairs: Set[frozenset] = set()
        self._near_pairs: Set[frozenset] = set()
        self.reward_history:   List[float] = []
        self.episode_rewards:  List[float] = []
        self.collision_history: List[int] = []
        self._ep_reward = self._ep_len = self._ep_cols = 0

    def reset(self):
        self.vehicles.clear()
        self.step_count = self.collision_count = self.near_miss_count = 0
        self.successful_crossings = 0
        self._spawn_counters = {d: 0 for d in "NSEW"}
        self._seq = self.phase_step_count = self.clearing_steps = 0
        self.right_of_way = 'NS'
        self._seen_pairs.clear(); self._near_pairs.clear()
        self.crossings_this_window = self._window_start = 0
        self.throughput_rate = self.avg_wait_time = 0.0
        self.congestion = {'NS': 0.0, 'EW': 0.0}
        self.sim_time_minutes = 420
        self.emergency_active = False
        self.reward_history.clear(); self.episode_rewards.clear()
        self.collision_history.clear()
        self._ep_reward = self._ep_len = self._ep_cols = 0

    def set_environment(self, env: str):
        if env in ENV_FACTORS:
            self.environment = env
            ef = ENV_FACTORS[env]
            for v in self.vehicles:
                vt = VEHICLE_TYPES[v.vtype]
                v.base_speed = BASE_SPEED * vt["speed"] * ef

    def step(self, agent) -> dict:
        self.step_count += 1
        self.sim_time_minutes += SIM_MINUTES_PER_STEP
        ef = ENV_FACTORS[self.environment]

        self._try_spawn(ef)
        self._update_analytics()

        state  = self._get_state()
        action = agent.act(state)
        self._update_row(action)

        for v in self.vehicles:
            self._move_vehicle(v, ef)

        col_ids, new_pairs = self._detect_collisions()
        self.collision_count += new_pairs
        for v in self.vehicles:
            if v.id in col_ids:
                v.collided = True

        new_near = self._detect_near_misses()
        self.near_miss_count += new_near

        newly_crossed = 0
        for v in self.vehicles:
            if v.exited and not v.crossed:
                v.crossed = True
                self.successful_crossings += 1
                self.crossings_this_window += 1
                newly_crossed += 1

        reward = self._compute_reward(col_ids, newly_crossed)
        next_state = self._get_state()
        agent.remember(state, action, reward, next_state, False)
        loss = agent.replay()

        self.vehicles = [
            v for v in self.vehicles
            if v.progress < 1.15 and not (v.collided and v.wait_time > 25)
        ]

        self.emergency_active = any(v.is_priority for v in self.vehicles)

        self.reward_history.append(round(reward, 2))
        self._ep_reward += reward; self._ep_len += 1; self._ep_cols += new_pairs
        if self._ep_len >= 200:
            self.episode_rewards.append(round(self._ep_reward / self._ep_len, 2))
            self.collision_history.append(self._ep_cols)
            self._ep_reward = self._ep_len = self._ep_cols = 0

        return {
            "vehicles":             [v.to_dict() for v in self.vehicles],
            "collision_event":      bool(col_ids),
            "collision_count":      self.collision_count,
            "near_miss_count":      self.near_miss_count,
            "successful_crossings": self.successful_crossings,
            "step_count":           self.step_count,
            "step_reward":          round(reward, 2),
            "loss":                 round(loss, 5) if loss else 0.0,
            "environment":          self.environment,
            "episode_rewards":      self.episode_rewards[-50:],
            "reward_history":       self.reward_history[-200:],
            "right_of_way":         self.right_of_way,
            "throughput_rate":      round(self.throughput_rate, 2),
            "queue_lengths":        self.queue_lengths,
            "congestion":           self.congestion,
            "avg_wait_time":        round(self.avg_wait_time, 1),
            "sim_time":             self._format_time(),
            "emergency_active":     self.emergency_active,
        }

    def _update_analytics(self):
        for d in "NSEW":
            self.queue_lengths[d] = sum(
                1 for v in self.vehicles
                if v.direction == d and v.approaching and v.progress > BRAKE_START - 0.05
            )
        window = self.step_count - self._window_start
        if window >= 100:
            self.throughput_rate = self.crossings_this_window
            self.crossings_this_window = 0
            self._window_start = self.step_count
        waiting = [v for v in self.vehicles if v.wait_time > 0]
        if waiting:
            self.avg_wait_time = sum(v.wait_time for v in waiting) / len(waiting)
            self.total_wait_steps += len(waiting)
        ns_q = self.queue_lengths['N'] + self.queue_lengths['S']
        ew_q = self.queue_lengths['E'] + self.queue_lengths['W']
        self.congestion['NS'] = round(min(ns_q / 4.0, 1.0), 2)
        self.congestion['EW'] = round(min(ew_q / 4.0, 1.0), 2)

    def _format_time(self) -> str:
        total = int(self.sim_time_minutes) % 1440
        h, m = divmod(total, 60)
        return f"{h:02d}:{m:02d}"

    def _get_spawn_interval(self) -> int:
        for start, end, interval in TRAFFIC_BANDS:
            if start <= self.step_count < end:
                return interval
        return 80

    def _try_spawn(self, ef: float):
        interval = self._get_spawn_interval()
        for d in "NSEW":
            self._spawn_counters[d] += 1
            if self._spawn_counters[d] < interval:
                continue
            count_dir = sum(1 for v in self.vehicles if v.direction == d)
            if count_dir >= 2:
                continue
            too_close = any(v.direction == d and v.progress < MIN_SPAWN_GAP for v in self.vehicles)
            if too_close:
                continue
            vtype = self._pick_vtype()
            self._seq += 1
            cfg = VEHICLE_TYPES[vtype]
            v = Vehicle(d, vtype=vtype, seq=self._seq)
            v.base_speed = BASE_SPEED * cfg["speed"] * ef
            v.speed = v.base_speed
            if vtype == 'ambulance':
                v.turn_intent = 'straight'
            else:
                r = random.random(); cum = 0.0
                for intent, w in TURN_WEIGHTS.items():
                    cum += w
                    if r < cum: v.turn_intent = intent; break
            self.vehicles.append(v)
            self._spawn_counters[d] = random.randint(0, 15)

    def _pick_vtype(self) -> str:
        r = random.random(); cum = 0.0
        for name, cfg in VEHICLE_TYPES.items():
            cum += cfg["spawn_w"]
            if r < cum: return name
        return "car"

    def _get_state(self) -> list:
        ns_wait = [v for v in self.vehicles if v.group == 'NS' and v.approaching and v.progress > BRAKE_START - 0.05]
        ew_wait = [v for v in self.vehicles if v.group == 'EW' and v.approaching and v.progress > BRAKE_START - 0.05]
        ns_int  = [v for v in self.vehicles if v.group == 'NS' and v.in_intersection]
        ew_int  = [v for v in self.vehicles if v.group == 'EW' and v.in_intersection]
        return [
            min(len(ns_wait) / 4.0, 1.0),
            min(len(ew_wait) / 4.0, 1.0),
            min(len(ns_int)  / 2.0, 1.0),
            min(len(ew_int)  / 2.0, 1.0),
            1.0 if any(v.is_priority for v in ns_wait) else 0.0,
            1.0 if any(v.is_priority for v in ew_wait) else 0.0,
            min(max((v.wait_time for v in ns_wait), default=0) / 120.0, 1.0),
            min(max((v.wait_time for v in ew_wait), default=0) / 120.0, 1.0),
        ]

    def _update_row(self, action: int):
        self.phase_step_count += 1
        if self.clearing_steps > 0:
            self.clearing_steps -= 1
            return
        ns_emg = any(v.is_priority for v in self.vehicles if v.group == 'NS' and v.approaching)
        ew_emg = any(v.is_priority for v in self.vehicles if v.group == 'EW' and v.approaching)
        if ns_emg and not ew_emg:
            desired = 'NS'
        elif ew_emg and not ns_emg:
            desired = 'EW'
        else:
            desired = 'NS' if action == ACTION_GRANT_NS else 'EW'
        if desired != self.right_of_way and self.phase_step_count >= MIN_PHASE_STEPS:
            if not any(v.group == self.right_of_way and v.in_intersection for v in self.vehicles):
                self.right_of_way = desired
                self.phase_step_count = 0
                self.clearing_steps = CLEARING_STEPS

    def _conflicts_with(self, v1: Vehicle, v2: Vehicle) -> bool:
        if v1.group != v2.group:
            return True
        if v1.direction == v2.direction:
            return False
        if v1.turn_intent == 'right' or v2.turn_intent == 'right':
            return False
        if (v1.turn_intent == 'straight' and v2.turn_intent in ('left', 'uturn')) or \
           (v2.turn_intent == 'straight' and v1.turn_intent in ('left', 'uturn')):
            return True
        return False

    def _move_vehicle(self, v: Vehicle, ef: float):
        if v.collided:
            v.speed = 0.0; v.wait_time += 1; return

        base = v.base_speed

        emg_corridor = (
            not v.is_priority and
            any(x.is_priority and self._conflicts_with(v, x) and x.approaching
                for x in self.vehicles)
        )

        # --- Arc turn movement ---
        if v.in_arc:
            # Different arc speeds based on the length of the turn trajectory
            if v.turn_intent == 'right':
                v.arc_progress += base * 7.5
            elif v.turn_intent == 'left':
                v.arc_progress += base * 4.5
            else:
                v.arc_progress += base * 4.0
                
            self._compute_arc_pos(v)
            if v.arc_progress >= 1.0:
                v.in_arc = False
                v.direction = v.arc_new_dir
                v.group = 'NS' if v.direction in ('N', 'S') else 'EW'
                v.progress = INTERSECTION_END + 0.01
                v.turned = True
                v.cleared = True
            v.speed = base
            return

        if v.in_intersection:
            v.speed = self._safe_follow_speed(v, base)
            # Initiate arc for turns as soon as entering the intersection
            if v.progress >= INTERSECTION_START and not v.turned:
                if v.turn_intent in ('right', 'left', 'uturn'):
                    self._start_arc(v)
                else:
                    v.turned = True
        elif v.progress >= STOP_PROGRESS:
            my_stop = self._queue_stop_pos(v)
            if v.cleared:
                v.speed = self._safe_follow_speed(v, base)
            elif self._has_clearance(v) and not emg_corridor:
                v.cleared = True
                v.speed = self._safe_follow_speed(v, base)
            else:
                v.speed = 0.0
                v.wait_time += 1
                v.progress = min(v.progress, my_stop)
        elif v.progress >= BRAKE_START:
            if v.cleared or (self._has_clearance(v) and not emg_corridor):
                v.speed = self._safe_follow_speed(v, base)
            else:
                t = (v.progress - BRAKE_START) / (STOP_PROGRESS - BRAKE_START)
                t = max(0.0, min(1.0, t))
                factor = 0.5 * (1.0 + math.cos(math.pi * t))
                desired_speed = base * max(0.02, factor)
                v.speed = min(desired_speed, self._safe_follow_speed(v, base))
        else:
            v.speed = self._safe_follow_speed(v, base)
            if emg_corridor and not v.cleared:
                v.speed = min(v.speed, base * 0.4)

        if not v.in_arc:
            v.progress += v.speed

        # Hard clamp
        if v.approaching and v.progress > STOP_PROGRESS and not v.cleared:
            v.progress = STOP_PROGRESS
            v.speed = 0.0
            v.wait_time += 1

    def _start_arc(self, v: Vehicle):
        v.in_arc = True
        v.arc_progress = 0.0
        x, y = v.get_xy()
        v.arc_start_x = x
        v.arc_start_y = y
        
        new_dir = TURN_TABLE[v.direction][v.turn_intent]
        # Entry/exit positions on intersection boundary
        entry_map = {
            'N': (275, 250), 'S': (325, 350),
            'E': (350, 275), 'W': (250, 325),
        }
        exit_map = {
            'N': (275, 350), 'S': (325, 250),
            'E': (250, 275), 'W': (350, 325),
        }
        
        ex, ey = entry_map.get(v.direction, (x, y))
        nx, ny = exit_map.get(new_dir, (300, 300))

        v.arc_entry  = (ex, ey)
        v.arc_exit   = (nx, ny)
        v.arc_new_dir = new_dir

        dir_angles = {'N': math.pi, 'S': 0, 'E': -math.pi/2, 'W': math.pi/2}
        v.arc_angle = dir_angles.get(v.direction, 0)

    def _compute_arc_pos(self, v: Vehicle):
        t = min(v.arc_progress, 1.0)
        cx, cy = 300.0, 300.0
        ex, ey = v.arc_entry
        nx, ny = v.arc_exit
        mx = (ex + nx) / 2 + (cx - (ex+nx)/2) * 0.7
        my = (ey + ny) / 2 + (cy - (ey+ny)/2) * 0.7

        v.arc_x = (1-t)**2 * ex + 2*(1-t)*t * mx + t**2 * nx
        v.arc_y = (1-t)**2 * ey + 2*(1-t)*t * my + t**2 * ny

        dx = 2*(1-t)*(mx-ex) + 2*t*(nx-mx)
        dy = 2*(1-t)*(my-ey) + 2*t*(ny-my)
        if abs(dx) + abs(dy) > 0.001:
            v.arc_angle = math.atan2(dy, dx) + math.pi/2

    def _queue_stop_pos(self, v: Vehicle) -> float:
        v_half = v.px_h / 600.0 / 2
        safe_gap = (SAFE_GAP_PX + 4) / 600.0
        ahead = [
            o for o in self.vehicles
            if o.id != v.id and o.direction == v.direction
            and o.approaching and o.progress > v.progress
        ]
        if not ahead:
            return STOP_PROGRESS
        rear = min(ahead, key=lambda o: o.progress)
        rear_half = rear.px_h / 600.0 / 2
        return rear.progress - rear_half - v_half - safe_gap

    def _has_clearance(self, v: Vehicle) -> bool:
        if v.cleared: return True
        
        if self.clearing_steps > 0 and not v.is_priority: return False
        
        # Priority override
        if not v.is_priority:
            priority_conflict = any(
                x.is_priority and x.id != v.id and self._conflicts_with(v, x) and
                x.approaching and x.progress > BRAKE_START - 0.1
                for x in self.vehicles
            )
            if priority_conflict:
                return False

        # Check cleared vehicles in intersection
        for x in self.vehicles:
            if x.id != v.id and x.cleared and not x.exited:
                if self._conflicts_with(v, x):
                    return False
                    
        # Yield to opposing straight traffic if turning left/uturn
        if v.turn_intent in ('left', 'uturn') and not v.is_priority:
            opp_dir = {'N': 'S', 'S': 'N', 'E': 'W', 'W': 'E'}[v.direction]
            opp_conflict = any(
                x.direction == opp_dir and x.turn_intent == 'straight' and
                ((x.approaching and x.progress > BRAKE_START) or (x.cleared and not x.exited))
                for x in self.vehicles
            )
            if opp_conflict:
                return False

        if v.is_priority: return True
        return v.group == self.right_of_way

    def _safe_follow_speed(self, v: Vehicle, base: float) -> float:
        v_front = v.progress + v.px_h / 600.0 / 2
        safe_gap = (SAFE_GAP_PX + 2) / 600.0
        taper_zone = 0.10
        min_gap = 1.0
        for o in self.vehicles:
            if o.id != v.id and o.direction == v.direction:
                o_rear = o.progress - o.px_h / 600.0 / 2
                gap = o_rear - v_front
                if 0 <= gap < min_gap:
                    min_gap = gap
        if min_gap < safe_gap:         return 0.0
        if min_gap < safe_gap + taper_zone:
            return base * ((min_gap - safe_gap) / taper_zone)
        return base

    def _detect_collisions(self):
        col_ids = set(); new_pairs = 0
        in_int = [v for v in self.vehicles if v.in_intersection and not v.collided]
        for i in range(len(in_int)):
            for j in range(i + 1, len(in_int)):
                v1, v2 = in_int[i], in_int[j]
                if v1.group == v2.group and v1.direction == v2.direction: 
                    # Same direction handled by safe_follow_speed mostly, but just in case
                    pass
                x1, y1 = v1.get_xy(); x2, y2 = v2.get_xy()
                if math.hypot(x1-x2, y1-y2) < 22:
                    pair = frozenset([v1.id, v2.id])
                    if pair not in self._seen_pairs:
                        self._seen_pairs.add(pair); new_pairs += 1
                    col_ids.add(v1.id); col_ids.add(v2.id)
        return col_ids, new_pairs

    def _detect_near_misses(self) -> int:
        count = 0
        in_or_near = [v for v in self.vehicles if v.in_intersection and not v.collided]
        for i in range(len(in_or_near)):
            for j in range(i + 1, len(in_or_near)):
                v1, v2 = in_or_near[i], in_or_near[j]
                if v1.group == v2.group and v1.direction == v2.direction: continue
                x1, y1 = v1.get_xy(); x2, y2 = v2.get_xy()
                dist = math.hypot(x1-x2, y1-y2)
                if 22 <= dist < 52:
                    pair = frozenset([v1.id, v2.id])
                    if pair not in self._near_pairs:
                        self._near_pairs.add(pair); count += 1
        return count

    def _compute_reward(self, col_ids: set, newly_crossed: int) -> float:
        r = 0.0
        r -= len(col_ids) * 60.0
        r += newly_crossed * 20.0
        for v in self.vehicles:
            if v.wait_time > 80:   r -= 0.4
            elif v.wait_time > 40: r -= 0.15
        for v in self.vehicles:
            if v.is_priority and v.in_intersection: r += 5.0
        ns_q = self.queue_lengths['N'] + self.queue_lengths['S']
        ew_q = self.queue_lengths['E'] + self.queue_lengths['W']
        if self.right_of_way == 'NS' and ns_q == 0 and ew_q > 0: r -= 1.5
        if self.right_of_way == 'EW' and ew_q == 0 and ns_q > 0: r -= 1.5
        r += self.throughput_rate * 0.1
        return r

    def get_stats(self) -> dict:
        return {
            "collision_count":      self.collision_count,
            "near_miss_count":      self.near_miss_count,
            "successful_crossings": self.successful_crossings,
            "step_count":           self.step_count,
            "avg_wait_time":        round(self.avg_wait_time, 1),
            "active_vehicles":      len(self.vehicles),
            "environment":          self.environment,
            "throughput_rate":      round(self.throughput_rate, 2),
            "queue_lengths":        self.queue_lengths,
            "congestion":           self.congestion,
            "episode_rewards":      self.episode_rewards[-50:],
            "collision_history":    self.collision_history[-50:],
            "right_of_way":         self.right_of_way,
            "sim_time":             self._format_time(),
            "emergency_active":     self.emergency_active,
        }
