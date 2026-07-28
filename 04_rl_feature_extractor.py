"""
Mid-game feature extractor for Rocket League replays parsed with rattletrap.

Input: a rattletrap-decoded JSON (the raw network-frame dump, with
'header' and 'content' top-level keys - i.e. exactly what
`rattletrap -i replay.replay > replay.json` produces).

Output: a flat dict of mid-game features (state of the match at a chosen
elapsed-time cutoff) + the final match result (label).

Key idea: the raw replay's frame['time'] includes kickoff countdowns and
goal-replay pauses, so it does NOT equal "seconds actually played". The
authoritative game clock is the replicated property
TAGame.GameEvent_Soccar_TA:SecondsRemaining, which counts down only while
the ball is live. We use that to find the frame index that corresponds to
your requested elapsed time (e.g. 150s = 2:30 played), then compute all
features using only frames up to that index.
"""

import json
from dataclasses import dataclass, field


@dataclass
class ActorState:
    class_name: str = None
    object_name: str = None
    props: dict = field(default_factory=dict)


def _flagged_int(value):
    """Extract an int from a rattletrap flagged_int reference, or None."""
    if value is None:
        return None
    fi = value.get("flagged_int")
    if fi is None:
        return None
    return fi.get("int")


def parse_replay(json_path):
    """Walk all frames once, building the actor/property timeline we need.

    Returns a dict with:
      - header: parsed header info (final score, per-player final stats, goal frames)
      - clock: list of (frame_idx, seconds_remaining)
      - hits: list of (frame_idx, team_num) from Ball_TA:HitTeamNum
      - team_of_actor: {actor_id: 0/1} resolved for Team_Soccar_TA actors
      - pri_team: {pri_actor_id: 0/1}
      - pri_name: {pri_actor_id: player name}
      - car_owner_pri: {car_actor_id: pri_actor_id}
      - boost_owner_car: {boost_component_actor_id: car_actor_id}
      - boost_history: {boost_component_actor_id: [(frame_idx, boost_0_to_100)]}
      - rb_history: {car_actor_id: [(frame_idx, x, y, z)]} position samples in uu
      - ground_history: {car_actor_id: [(frame_idx, bool_on_ground)]}
      - frame_times: [fr_time_0, fr_time_1, ...] cumulative replay wall-clock seconds
    """
    with open(json_path) as f:
        data = json.load(f)

    header_props = {
        k: v.get("value", {})
        for k, v in data["header"]["body"]["properties"]["elements"]
    }

    def scalar(v):
        # header property values are like {'int': 4} or {'float': 1.2} etc.
        for key in ("int", "float", "str", "q_word", "name", "bool"):
            if key in v:
                return v[key]
        return v

    team0_score = scalar(header_props.get("Team0Score", {"int": None}))
    team1_score = scalar(header_props.get("Team1Score", {"int": None}))
    winning_team = scalar(header_props.get("WinningTeam", {"int": None}))

    goal_frames = []  # (frame, team)
    goals_arr = header_props.get("Goals", {}).get("array", [])
    for g in goals_arr:
        gp = {k: scalar(v.get("value", {})) for k, v in g["elements"]}
        goal_frames.append((gp.get("frame"), gp.get("PlayerTeam")))

    header_info = {
        "team0_score_final": team0_score,
        "team1_score_final": team1_score,
        "winning_team": winning_team,
        "goal_frames": goal_frames,  # ground truth from header, used only to
                                     # count goals *before* our cutoff
    }

    actors = {}  # actor_id -> ActorState
    team_of_actor = {}       # Team_Soccar_TA actor_id -> 0/1
    pri_team_link = {}       # PRI actor_id -> Team actor_id (resolve later)
    pri_name = {}            # PRI actor_id -> name
    car_owner_pri = {}       # Car actor_id -> PRI actor_id
    boost_owner_car = {}     # BoostComponent actor_id -> Car actor_id
    boost_history = {}       # BoostComponent actor_id -> [(frame_idx, amount)]
    clock = []               # (frame_idx, seconds_remaining)
    hits = []                # (frame_idx, team_num)

    # RBState location/velocity is given in "unreal units" x100 (integer-quantized).
    # Divide by RB_SCALE to get back to standard uu (verified against known
    # kickoff spot coordinates and typical car ground height ~17uu).
    RB_SCALE = 100.0

    rb_history = {}          # Car actor_id -> [(frame_idx, x, y, z)] in uu, chronological
    # running "last known" full state per car actor, since RBState updates
    # only carry the sub-fields that changed
    rb_last = {}             # Car actor_id -> [x, y, z]
    ground_history = {}      # Car actor_id -> [(frame_idx, bool_on_ground)]
    frame_times = []         # frame_idx -> fr['time'] (cumulative replay wall clock)

    frames = data["content"]["body"]["frames"]

    for fi, fr in enumerate(frames):
        frame_times.append(fr["time"])
        for rep in fr["replications"]:
            actor_id = rep["actor_id"]["value"]
            val = rep["value"]

            if "spawned" in val:
                sp = val["spawned"]
                actors[actor_id] = ActorState(
                    class_name=sp["class_name"], object_name=sp["object_name"]
                )
                if sp["class_name"] == "TAGame.Team_Soccar_TA":
                    if sp["object_name"].endswith("Team0"):
                        team_of_actor[actor_id] = 0
                    elif sp["object_name"].endswith("Team1"):
                        team_of_actor[actor_id] = 1

            elif "updated" in val:
                st = actors.get(actor_id)
                if st is None:
                    continue
                for u in val["updated"]:
                    name = u["name"]
                    st.props[name] = u["value"]

                    if name == "Engine.PlayerReplicationInfo:Team":
                        team_actor = _flagged_int(u["value"])
                        if team_actor is not None:
                            pri_team_link[actor_id] = team_actor

                    elif name == "Engine.PlayerReplicationInfo:PlayerName":
                        pri_name[actor_id] = u["value"].get("string")

                    elif name == "Engine.Pawn:PlayerReplicationInfo":
                        pri_actor = _flagged_int(u["value"])
                        if pri_actor is not None:
                            car_owner_pri[actor_id] = pri_actor

                    elif name == "TAGame.CarComponent_TA:Vehicle":
                        car_actor = _flagged_int(u["value"])
                        if car_actor is not None:
                            boost_owner_car[actor_id] = car_actor

                    elif name == "TAGame.CarComponent_Boost_TA:ReplicatedBoost":
                        amt = u["value"].get("boost", {}).get("boostAmount")
                        if amt is not None:
                            boost_history.setdefault(actor_id, []).append((fi, amt))

                    elif name == "TAGame.GameEvent_Soccar_TA:SecondsRemaining":
                        clock.append((fi, u["value"].get("int")))

                    elif name == "TAGame.Ball_TA:HitTeamNum":
                        hits.append((fi, u["value"].get("byte")))

                    elif name == "TAGame.RBActor_TA:ReplicatedRBState":
                        if st.class_name == "TAGame.Car_TA":
                            rbs = u["value"].get("rigid_body_state", {})
                            loc = rbs.get("location")
                            if loc is not None:
                                rb_last[actor_id] = [
                                    loc["x"] / RB_SCALE,
                                    loc["y"] / RB_SCALE,
                                    loc["z"] / RB_SCALE,
                                ]
                            if actor_id in rb_last:
                                x, y, z = rb_last[actor_id]
                                rb_history.setdefault(actor_id, []).append((fi, x, y, z))

                    elif name == "TAGame.Vehicle_TA:bDriving":
                        # bDriving is used as the standard "wheels on ground" proxy
                        # in replay analytics (true while grounded, false while airborne)
                        on_ground = u["value"].get("boolean")
                        if on_ground is not None:
                            ground_history.setdefault(actor_id, []).append((fi, on_ground))

            # 'destroyed' entries are ignored - we keep last-known state,
            # which is fine since we only ever query "as of cutoff frame".

    pri_team = {}
    for pri_actor, team_actor in pri_team_link.items():
        if team_actor in team_of_actor:
            pri_team[pri_actor] = team_of_actor[team_actor]

    return {
        "header": header_info,
        "clock": clock,
        "hits": hits,
        "team_of_actor": team_of_actor,
        "pri_team": pri_team,
        "pri_name": pri_name,
        "car_owner_pri": car_owner_pri,
        "boost_owner_car": boost_owner_car,
        "boost_history": boost_history,
        "rb_history": rb_history,
        "ground_history": ground_history,
        "frame_times": frame_times,
        "num_frames": len(frames),
    }


def find_cutoff_frame(clock, target_elapsed_seconds):
    """Return the frame index at which `target_elapsed_seconds` of actual
    game time have been played, using the SecondsRemaining countdown.

    Returns (cutoff_frame_idx, ok) where ok=False means the match didn't
    last long enough to reach that elapsed time (e.g. quick concedes),
    in which case cutoff_frame_idx is the last frame with valid clock data.
    """
    if not clock:
        return None, False

    initial_remaining = clock[0][1]
    target_remaining = initial_remaining - target_elapsed_seconds

    cutoff = None
    for frame_idx, remaining in clock:
        if remaining <= target_remaining:
            cutoff = frame_idx
            break

    if cutoff is None:
        # match ended (or data ends) before reaching target elapsed time
        return clock[-1][0], False
    return cutoff, True


def boost_at_frame(boost_history, actor_id, cutoff_frame, default=33.3):
    """Last known boost amount for an actor at/just before cutoff_frame."""
    hist = boost_history.get(actor_id)
    if not hist:
        return default
    val = default
    for fi, amt in hist:
        if fi > cutoff_frame:
            break
        val = amt
    return val


# Standard field convention (matches ballchasing/carball): team 0 (blue)
# defends the -Y backwall and attacks toward +Y; team 1 (orange) is the
# mirror. Field half-length is ~5120uu, so thirds split at +/- 1706.7uu.
ATTACK_DIR = {0: 1, 1: -1}
THIRD_BOUNDARY = 5120 / 3.0


def _car_movement_stats(rb_samples, frame_times, cutoff_frame, attack_dir):
    """Given one car's chronological (frame, x, y, z) samples, compute
    distance covered, average speed, and time spent in each third of the
    field, all restricted to frames <= cutoff_frame.

    Distance/speed use the straight-line distance between consecutive known
    positions divided by the real elapsed time between them (frame_times),
    so paused frames don't inflate speed. Time-in-third is accumulated the
    same way: each inter-sample interval is credited to whichever third the
    car was in at the start of that interval.
    """
    samples = [s for s in rb_samples if s[0] <= cutoff_frame]
    total_distance = 0.0
    total_time = 0.0
    time_defensive = 0.0
    time_offensive = 0.0

    for i in range(len(samples) - 1):
        f0, x0, y0, z0 = samples[i]
        f1, x1, y1, z1 = samples[i + 1]
        dt = frame_times[f1] - frame_times[f0]
        if dt <= 0:
            continue

        dist = ((x1 - x0) ** 2 + (y1 - y0) ** 2 + (z1 - z0) ** 2) ** 0.5
        total_distance += dist
        total_time += dt

        effective_y = y0 * attack_dir
        if effective_y > THIRD_BOUNDARY:
            time_offensive += dt
        elif effective_y < -THIRD_BOUNDARY:
            time_defensive += dt

    avg_speed = (total_distance / total_time) if total_time > 0 else None
    return {
        "total_distance": total_distance,
        "avg_speed": avg_speed,
        "time_defensive_third": time_defensive,
        "time_offensive_third": time_offensive,
    }


def _car_ground_time(ground_samples, frame_times, cutoff_frame):
    """Total seconds a car spent with bDriving=True up to cutoff_frame."""
    events = [s for s in ground_samples if s[0] <= cutoff_frame]
    if not events:
        return 0.0

    total = 0.0
    for i in range(len(events)):
        f0, state = events[i]
        f1 = events[i + 1][0] if i + 1 < len(events) else cutoff_frame
        if state:
            total += max(0.0, frame_times[f1] - frame_times[f0])
    return total


def _derive_winning_team(header):
    """Determine the winning team from final scores (always present),
    rather than the header's 'WinningTeam' field, which is only populated
    for some replays (missing on ties, forfeits, some older replay
    versions) and was leaving ~half of extracted rows with NaN.

    Falls back to the header field only if scores themselves are missing.
    """
    t0 = header.get("team0_score_final")
    t1 = header.get("team1_score_final")
    if t0 is not None and t1 is not None:
        if t0 > t1:
            return 0
        if t1 > t0:
            return 1
        return None  # genuine tie (rare, only possible in playlists without OT)
    return header.get("winning_team")


def extract_features(json_path, target_elapsed_seconds=150):
    parsed = parse_replay(json_path)
    header = parsed["header"]

    cutoff_frame, reached_target = find_cutoff_frame(
        parsed["clock"], target_elapsed_seconds
    )

    # --- goals so far (from header ground truth, using frame < cutoff) ---
    goals_team0 = sum(
        1 for f, t in header["goal_frames"] if f is not None and f <= cutoff_frame and t == 0
    )
    goals_team1 = sum(
        1 for f, t in header["goal_frames"] if f is not None and f <= cutoff_frame and t == 1
    )

    # --- possession proxy: time between consecutive touches credited to
    #     whichever team last touched the ball, restricted to <= cutoff ---
    hits_before = [(f, t) for f, t in parsed["hits"] if f <= cutoff_frame]
    poss_frames = {0: 0, 1: 0}
    for i in range(len(hits_before)):
        f0, team = hits_before[i]
        f1 = hits_before[i + 1][0] if i + 1 < len(hits_before) else cutoff_frame
        if team in (0, 1):
            poss_frames[team] += max(0, f1 - f0)
    total_poss = poss_frames[0] + poss_frames[1]
    poss_team0_pct = (poss_frames[0] / total_poss) if total_poss > 0 else 0.5
    poss_team1_pct = 1 - poss_team0_pct
    touches_team0 = sum(1 for _, t in hits_before if t == 0)
    touches_team1 = sum(1 for _, t in hits_before if t == 1)

    # --- boost: average of each car's last-known boost, grouped by team ---
    boosts = {0: [], 1: []}
    for boost_actor, car_actor in parsed["boost_owner_car"].items():
        pri_actor = parsed["car_owner_pri"].get(car_actor)
        team = parsed["pri_team"].get(pri_actor)
        if team in (0, 1):
            amt = boost_at_frame(parsed["boost_history"], boost_actor, cutoff_frame)
            boosts[team].append(amt)
    avg_boost_team0 = sum(boosts[0]) / len(boosts[0]) if boosts[0] else None
    avg_boost_team1 = sum(boosts[1]) / len(boosts[1]) if boosts[1] else None

    # --- movement (distance/speed/thirds) + on-ground time, per team ---
    # A player can get demolished and respawn into a brand-new Car_TA actor
    # id, so first merge every car actor's samples back onto the owning
    # PRI (player), chronologically, before computing per-player stats.
    frame_times = parsed["frame_times"]

    rb_by_pri = {}
    ground_by_pri = {}
    for car_actor, pri_actor in parsed["car_owner_pri"].items():
        rb_by_pri.setdefault(pri_actor, []).extend(
            parsed["rb_history"].get(car_actor, [])
        )
        ground_by_pri.setdefault(pri_actor, []).extend(
            parsed["ground_history"].get(car_actor, [])
        )
    for pri_actor in rb_by_pri:
        rb_by_pri[pri_actor].sort(key=lambda s: s[0])
    for pri_actor in ground_by_pri:
        ground_by_pri[pri_actor].sort(key=lambda s: s[0])

    movement = {0: [], 1: []}     # list of per-player stat dicts, per team
    ground_secs = {0: [], 1: []}  # per-player on-ground seconds, per team

    for pri_actor, rb_samples in rb_by_pri.items():
        team = parsed["pri_team"].get(pri_actor)
        if team not in (0, 1):
            continue

        stats = _car_movement_stats(rb_samples, frame_times, cutoff_frame, ATTACK_DIR[team])
        movement[team].append(stats)

        ground_samples = ground_by_pri.get(pri_actor, [])
        ground_secs[team].append(_car_ground_time(ground_samples, frame_times, cutoff_frame))

    def _team_movement_agg(team):
        cars = movement[team]
        if not cars:
            return {"avg_speed": None, "total_distance": None,
                    "time_defensive_third": None, "time_offensive_third": None}
        speeds = [c["avg_speed"] for c in cars if c["avg_speed"] is not None]
        return {
            "avg_speed": (sum(speeds) / len(speeds)) if speeds else None,
            "total_distance": sum(c["total_distance"] for c in cars),
            "time_defensive_third": sum(c["time_defensive_third"] for c in cars) / len(cars),
            "time_offensive_third": sum(c["time_offensive_third"] for c in cars) / len(cars),
        }

    mv0 = _team_movement_agg(0)
    mv1 = _team_movement_agg(1)
    ground0 = (sum(ground_secs[0]) / len(ground_secs[0])) if ground_secs[0] else None
    ground1 = (sum(ground_secs[1]) / len(ground_secs[1])) if ground_secs[1] else None

    features = {
        "cutoff_target_seconds": target_elapsed_seconds,
        "cutoff_reached": reached_target,
        "cutoff_frame": cutoff_frame,
        "num_frames_total": parsed["num_frames"],

        "goals_team0_at_cutoff": goals_team0,
        "goals_team1_at_cutoff": goals_team1,
        "goal_diff_at_cutoff": goals_team0 - goals_team1,

        "possession_team0_pct": poss_team0_pct,
        "possession_team1_pct": poss_team1_pct,
        "touches_team0_at_cutoff": touches_team0,
        "touches_team1_at_cutoff": touches_team1,

        "avg_boost_team0_at_cutoff": avg_boost_team0,
        "avg_boost_team1_at_cutoff": avg_boost_team1,

        # avg_speed: uu/s, averaged across each team's players
        "avg_speed_team0": mv0["avg_speed"],
        "avg_speed_team1": mv1["avg_speed"],
        # total_distance: uu, summed across each team's players
        "total_distance_team0": mv0["total_distance"],
        "total_distance_team1": mv1["total_distance"],
        # time_on_ground: seconds, averaged per player on the team
        "time_on_ground_team0": ground0,
        "time_on_ground_team1": ground1,
        # time_defensive_third / time_offensive_third: seconds, averaged per player
        "time_defensive_third_team0": mv0["time_defensive_third"],
        "time_defensive_third_team1": mv1["time_defensive_third"],
        "time_offensive_third_team0": mv0["time_offensive_third"],
        "time_offensive_third_team1": mv1["time_offensive_third"],

        # labels / ground truth, NOT to be used as input features
        "final_team0_score": header["team0_score_final"],
        "final_team1_score": header["team1_score_final"],
        "final_winning_team": _derive_winning_team(header),
    }
    return features


if __name__ == "__main__":
    import sys
    if len(sys.argv) < 2:
        print("Usage: python rl_feature_extractor.py <path_to_parsed_json>")
        sys.exit(1)
    feats = extract_features(sys.argv[1], target_elapsed_seconds=150)
    print(json.dumps(feats, indent=2))
