#!/usr/bin/env python3
import argparse
import math
import os
import sys
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

from rosbag2_py import SequentialReader, StorageOptions, ConverterOptions
from rclpy.serialization import deserialize_message
from rosidl_runtime_py.utilities import get_message


# default topics
SPAWN_TOPIC_DEFAULT = "/carla/spawn"
LOC_TOPIC_DEFAULT = "/localization/kinematic_state"
VEL_TOPIC_DEFAULT = "/vehicle/status/velocity_status"

OBJECTS_TOPIC_DEFAULT = "/perception/object_recognition/objects"

MAX_VELOCITY_TOPIC_DEFAULT = "/planning/scenario_planning/max_velocity"
CMD_VEL_TOPIC_DEFAULT = "/api/control/command/velocity"
CMD_ACC_TOPIC_DEFAULT = "/api/control/command/acceleration"


# logging to file for llm
class TeeOutput:
    """Write to both stdout and a log file."""
    def __init__(self, log_path: str):
        os.makedirs(os.path.dirname(log_path), exist_ok=True)
        self.terminal = sys.stdout
        self.log = open(log_path, "w", encoding="utf-8")

    def write(self, msg: str):
        self.terminal.write(msg)
        self.log.write(msg)

    def flush(self):
        self.terminal.flush()
        self.log.flush()

    def close(self):
        self.log.close()


# bag helpers
def open_reader(bag_path: str) -> Tuple[SequentialReader, Dict[str, str]]:
    reader = SequentialReader()
    storage = StorageOptions(uri=bag_path, storage_id="sqlite3")
    converter = ConverterOptions("cdr", "cdr")
    reader.open(storage, converter)
    topic_types = {t.name: t.type for t in reader.get_all_topics_and_types()}
    return reader, topic_types


def bag_time_to_sec(ts_ns: int) -> float:
    return ts_ns * 1e-9


def msg_time(msg: Any, bag_ts_ns: Optional[int] = None) -> float:
    """Prefer msg.header.stamp or msg.stamp; fallback to bag timestamp."""
    if hasattr(msg, "header") and hasattr(msg.header, "stamp"):
        return float(msg.header.stamp.sec) + float(msg.header.stamp.nanosec) * 1e-9
    if hasattr(msg, "stamp"):
        return float(msg.stamp.sec) + float(msg.stamp.nanosec) * 1e-9
    if bag_ts_ns is None:
        return 0.0
    return bag_time_to_sec(bag_ts_ns)


def safe_getattr(obj: Any, name: str, default=None):
    return getattr(obj, name, default)


def list_public_attrs(obj: Any, limit: int = 60) -> List[str]:
    try:
        names = [n for n in dir(obj) if not n.startswith("_")]
        return names[:limit]
    except Exception:
        return []


# topic extraction helpers
def extract_velocity_report_longitudinal(msg: Any) -> Optional[float]:
    for field in ["longitudinal_velocity", "velocity", "speed"]:
        v = safe_getattr(msg, field, None)
        if isinstance(v, (int, float)):
            return float(v)
    return None


def extract_velocity_limit_value(msg: Any) -> Tuple[Optional[float], Optional[str]]:
    candidates = [
        "max_velocity", "velocity", "speed", "max_speed", "value",
        "max_velocity_mps", "limit", "velocity_limit",
    ]
    for f in candidates:
        v = safe_getattr(msg, f, None)
        if isinstance(v, (int, float)):
            return float(v), f

    nested = safe_getattr(msg, "velocity_limit", None)
    if nested is not None:
        for f in candidates:
            v = safe_getattr(nested, f, None)
            if isinstance(v, (int, float)):
                return float(v), f"velocity_limit.{f}"

    return None, None


def extract_velocity_command_value(msg: Any) -> Tuple[Optional[float], Optional[str]]:
    # depend on Autoware versions (msg definitions may vary)
    candidates = [
        "longitudinal_velocity", "velocity", "speed", "target_velocity",
        "longitudinal_speed", "target_speed"
    ]
    for f in candidates:
        v = safe_getattr(msg, f, None)
        if isinstance(v, (int, float)):
            return float(v), f
    cmd = safe_getattr(msg, "command", None)
    if cmd is not None:
        for f in candidates:
            v = safe_getattr(cmd, f, None)
            if isinstance(v, (int, float)):
                return float(v), f"command.{f}"
    return None, None


def extract_accel_command_value(msg: Any) -> Tuple[Optional[float], Optional[str]]:
    # depend on Autoware versions (msg definitions may vary)
    candidates = [
        "acceleration", "longitudinal_acceleration", "accel",
        "target_acceleration", "longitudinal_accel"
    ]
    for f in candidates:
        v = safe_getattr(msg, f, None)
        if isinstance(v, (int, float)):
            return float(v), f
    cmd = safe_getattr(msg, "command", None)
    if cmd is not None:
        for f in candidates:
            v = safe_getattr(cmd, f, None)
            if isinstance(v, (int, float)):
                return float(v), f"command.{f}"
    return None, None


def is_zero(v: Optional[float], eps: float) -> bool:
    return v is not None and abs(v) <= eps


def extract_xy_from_geometry_point(p: Any) -> Optional[Tuple[float, float]]:
    x = safe_getattr(p, "x", None)
    y = safe_getattr(p, "y", None)
    if isinstance(x, (int, float)) and isinstance(y, (int, float)):
        return float(x), float(y)
    return None


def extract_pose_xy(pose_msg: Any) -> Optional[Tuple[float, float]]:
    if pose_msg is None:
        return None

    # PoseWithCovarianceStamped: .pose.pose.position
    pose = safe_getattr(pose_msg, "pose", None)
    if pose is not None:
        pose2 = safe_getattr(pose, "pose", None)
        if pose2 is not None:
            pos = safe_getattr(pose2, "position", None)
            xy = extract_xy_from_geometry_point(pos)
            if xy:
                return xy

        # PoseStamped: .pose.position
        pos = safe_getattr(pose, "position", None)
        xy = extract_xy_from_geometry_point(pos)
        if xy:
            return xy

    # PoseWithCovariance: .pose.position
    pos = safe_getattr(pose_msg, "position", None)
    xy = extract_xy_from_geometry_point(pos)
    if xy:
        return xy

    return None


def extract_predicted_object_xy(obj: Any) -> Optional[Tuple[float, float]]:
    """
    Robust extraction for autoware_perception_msgs/msg/PredictedObject.
    """
    kin = safe_getattr(obj, "kinematics", None)
    if kin is not None:
        # initial_pose_with_covariance
        ipwc = safe_getattr(kin, "initial_pose_with_covariance", None)
        xy = extract_pose_xy(ipwc)
        if xy:
            return xy

        # pose_with_covariance
        pwc = safe_getattr(kin, "pose_with_covariance", None)
        xy = extract_pose_xy(pwc)
        if xy:
            return xy

        # pose
        pose = safe_getattr(kin, "pose", None)
        xy = extract_pose_xy(pose)
        if xy:
            return xy

        # predicted_paths fallback
        paths = safe_getattr(kin, "predicted_paths", None)
        if paths:
            try:
                p0 = paths[0]
                path = safe_getattr(p0, "path", None)
                if path:
                    pose = safe_getattr(path[0], "pose", None)
                    xy = extract_pose_xy(pose)
                    if xy:
                        return xy
            except Exception:
                pass

    return None


# find the interaction window based on carla spawn api
def find_interaction(
    bag: str, spawn_topic: str, loc_topic: str
) -> Tuple[Optional[float], Optional[float], Optional[Tuple[float, float]]]:
    """
    Returns (min_dist, t_closest, pedestrian_xy_from_spawn).
    """
    reader, types = open_reader(bag)

    if spawn_topic not in types:
        print(f"[ERROR] spawn topic not found: {spawn_topic}")
        return None, None, None
    if loc_topic not in types:
        print(f"[ERROR] localization topic not found: {loc_topic}")
        return None, None, None

    spawn_t = get_message(types[spawn_topic])
    loc_t = get_message(types[loc_topic])

    ped_xy = None
    t_spawn = None
    min_d = float("inf")
    t_min = None

    while reader.has_next():
        topic, data, ts_ns = reader.read_next()

        if topic == spawn_topic and ped_xy is None:
            msg = deserialize_message(data, spawn_t)
            try:
                ped_xy = (
                    float(msg.initial_state.pose_covariance.pose.position.x),
                    float(msg.initial_state.pose_covariance.pose.position.y),
                )
                t_spawn = msg_time(msg, ts_ns)
                print(f"[SPAWN] pedestrian @ t={t_spawn:.3f}s pos=({ped_xy[0]:.2f},{ped_xy[1]:.2f})")
            except Exception as e:
                print(f"[ERROR] Failed to parse spawn message: {e}")
                print("  available fields (sample):", ", ".join(list_public_attrs(msg)))
                return None, None, None

        elif topic == loc_topic and ped_xy is not None:
            msg = deserialize_message(data, loc_t)
            t = msg_time(msg, ts_ns)
            try:
                ex = float(msg.pose.pose.position.x)
                ey = float(msg.pose.pose.position.y)
            except Exception:
                continue

            d = math.hypot(ex - ped_xy[0], ey - ped_xy[1])
            if d < min_d:
                min_d = d
                t_min = t

    if ped_xy is None or t_min is None:
        return None, None, ped_xy
    return min_d, t_min, ped_xy


# Use 2 window design because 3d object detection often happens earlier than vehile stop
@dataclass
class Windows:
    t_closest: float
    perception_t0: float
    perception_t1: float
    outcome_t0: float
    outcome_t1: float


def build_windows(
    t_closest: float,
    perception_before: float,
    perception_after: float,
    outcome_before: float,
    outcome_after: float,
) -> Windows:
    p0 = t_closest - perception_before
    p1 = t_closest - perception_after
    o0 = t_closest - outcome_before
    o1 = t_closest + outcome_after
    return Windows(t_closest, p0, p1, o0, o1)


# Vehilce motion check
@dataclass
class VehicleStopResult:
    topic_present: bool
    msg_count: int
    min_abs_v: Optional[float]
    last_v: Optional[float]
    max_low_speed_duration: float
    stopped: bool


def check_vehicle_stop_robust(
    bag: str,
    vel_topic: str,
    t0: float,
    t1: float,
    v_stop_thresh: float,
    min_stop_duration: float,
) -> VehicleStopResult:
    reader, types = open_reader(bag)

    print("\n[STEP 1] Outcome: Vehicle stop check (robust)")
    print(f"  topic: {vel_topic}")
    print(f"  window: [{t0:.3f}, {t1:.3f}]")
    print(f"  v_stop_thresh: {v_stop_thresh:.3f} m/s, min_stop_duration: {min_stop_duration:.2f}s")

    if vel_topic not in types:
        print("  RESULT: topic not recorded")
        return VehicleStopResult(False, 0, None, None, 0.0, False)

    vel_t = get_message(types[vel_topic])

    samples: List[Tuple[float, float]] = []
    while reader.has_next():
        topic, data, ts_ns = reader.read_next()
        if topic != vel_topic:
            continue
        msg = deserialize_message(data, vel_t)
        t = msg_time(msg, ts_ns)
        if t0 <= t <= t1:
            v = extract_velocity_report_longitudinal(msg)
            if v is not None:
                samples.append((t, float(v)))

    if not samples:
        print("  RESULT: no velocity data in window")
        return VehicleStopResult(True, 0, None, None, 0.0, False)

    samples.sort(key=lambda x: x[0])
    min_abs_v = min(abs(v) for _, v in samples)
    last_v = samples[-1][1]

    # longest continuous duration with |v| < threshold
    max_dur = 0.0
    cur_dur = 0.0
    in_low = False

    for i in range(len(samples) - 1):
        t_i, v_i = samples[i]
        t_j, _ = samples[i + 1]
        dt = max(0.0, t_j - t_i)
        low = abs(v_i) < v_stop_thresh

        if low:
            if not in_low:
                in_low = True
                cur_dur = 0.0
            cur_dur += dt
            max_dur = max(max_dur, cur_dur)
        else:
            in_low = False
            cur_dur = 0.0

    stopped = max_dur >= min_stop_duration

    print(f"  msgs in window: {len(samples)}")
    print(f"  min |v| = {min_abs_v:.3f} m/s")
    print(f"  last v  = {last_v:.3f} m/s")
    print(f"  longest low-speed duration (|v|<{v_stop_thresh:.2f}) = {max_dur:.2f}s")
    print(f"  RESULT: {'STOPPED' if stopped else 'NOT STOPPED'}")

    return VehicleStopResult(True, len(samples), min_abs_v, last_v, max_dur, stopped)


# 3D object perception check
@dataclass
class ObjectsNearPedResult:
    topic_present: bool
    msg_count: int
    total_objects_sum: int
    parsed_pose_objects: int
    matched_objects: int
    min_obj_dist_to_ped: Optional[float]
    has_pedestrian_evidence: bool


def check_objects_near_pedestrian(
    bag: str,
    objects_topic: str,
    t0: float,
    t1: float,
    ped_xy: Tuple[float, float],
    match_radius: float,
    debug_print_once: bool = False,
) -> ObjectsNearPedResult:
    reader, types = open_reader(bag)

    print("\n[STEP 2] Primary cause: 3D object perception (pedestrian-associated)")
    print(f"  topic: {objects_topic}")
    print(f"  window: [{t0:.3f}, {t1:.3f}]")
    print(f"  ped_xy: ({ped_xy[0]:.2f},{ped_xy[1]:.2f}), match_radius: {match_radius:.1f} m")

    if objects_topic not in types:
        print("  RESULT: topic not recorded")
        return ObjectsNearPedResult(False, 0, 0, 0, 0, None, False)

    msg_t = get_message(types[objects_topic])

    msg_count = 0
    total_objects_sum = 0
    parsed_pose_objects = 0
    matched = 0
    min_dist = None

    printed = False

    while reader.has_next():
        topic, data, ts_ns = reader.read_next()
        if topic != objects_topic:
            continue

        msg = deserialize_message(data, msg_t)
        t = msg_time(msg, ts_ns)
        if not (t0 <= t <= t1):
            continue

        msg_count += 1
        objs = safe_getattr(msg, "objects", None)
        if not objs:
            continue

        total_objects_sum += len(objs)

        # optional debug: print fields for first object once
        if debug_print_once and not printed and len(objs) > 0:
            printed = True
            o0 = objs[0]
            print("  [DEBUG] First object fields (sample):", ", ".join(list_public_attrs(o0)))
            kin = safe_getattr(o0, "kinematics", None)
            if kin is not None:
                print("  [DEBUG] First object.kinematics fields (sample):", ", ".join(list_public_attrs(kin)))

        for o in objs:
            xy = extract_predicted_object_xy(o)
            if xy is None:
                continue
            parsed_pose_objects += 1
            d = math.hypot(xy[0] - ped_xy[0], xy[1] - ped_xy[1])
            if min_dist is None or d < min_dist:
                min_dist = d
            if d <= match_radius:
                matched += 1

    has_ped = matched > 0
    print(f"  msgs in window: {msg_count}")
    print(f"  total objects observed (sum over msgs): {total_objects_sum}")
    print(f"  objects with parsed pose: {parsed_pose_objects}")
    if min_dist is None:
        print("  min object distance to pedestrian: N/A (no object poses parsed)")
    else:
        print(f"  min object distance to pedestrian: {min_dist:.2f} m")
    print(f"  matched objects within radius: {matched}")
    print(f"  RESULT: {'PEDESTRIAN EVIDENCE' if has_ped else 'NO PEDESTRIAN EVIDENCE'}")

    return ObjectsNearPedResult(True, msg_count, total_objects_sum, parsed_pose_objects, matched, min_dist, has_ped)


# Planner velocity check
@dataclass
class PlannerReaction:
    max_vel_topic_present: bool
    cmd_vel_topic_present: bool
    cmd_acc_topic_present: bool

    maxvel_msgs: int
    maxvel_zero_msgs: int
    maxvel_min: Optional[float]
    maxvel_last: Optional[float]
    maxvel_parse_fail: int

    cmdvel_msgs: int
    cmdvel_min: Optional[float]
    cmdvel_last: Optional[float]
    cmdvel_parse_fail: int

    cmdacc_msgs: int
    cmdacc_min: Optional[float]
    cmdacc_last: Optional[float]
    cmdacc_parse_fail: int

    reacted: bool
    reacted_reason: str


def check_planner_reaction(
    bag: str,
    t0: float,
    t1: float,
    max_velocity_topic: str,
    cmd_vel_topic: str,
    cmd_acc_topic: str,
    vlim_zero_eps: float,
    cmdvel_stop_thresh: float,
    decel_thresh: float,
    debug_print_once: bool = False,
) -> PlannerReaction:
    reader, types = open_reader(bag)

    print("\n[STEP 3] Context: Planner reaction sanity-check")
    print(f"  window: [{t0:.3f}, {t1:.3f}]")
    print("  topics:")
    print(f"    - max_velocity: {max_velocity_topic}")
    print(f"    - cmd velocity: {cmd_vel_topic}")
    print(f"    - cmd accel   : {cmd_acc_topic}")
    print("  thresholds:")
    print(f"    - max_velocity ~0 eps: {vlim_zero_eps:.3f} m/s")
    print(f"    - cmd velocity stop threshold: {cmdvel_stop_thresh:.3f} m/s")
    print(f"    - decel threshold (negative): {decel_thresh:.3f} m/s^2")

    maxvel_present = max_velocity_topic in types
    cmdvel_present = cmd_vel_topic in types
    cmdacc_present = cmd_acc_topic in types

    maxvel_t = get_message(types[max_velocity_topic]) if maxvel_present else None
    cmdvel_t = get_message(types[cmd_vel_topic]) if cmdvel_present else None
    cmdacc_t = get_message(types[cmd_acc_topic]) if cmdacc_present else None

    maxvel_vals: List[float] = []
    maxvel_zero = 0
    maxvel_fail = 0

    cmdvel_vals: List[float] = []
    cmdvel_fail = 0

    cmdacc_vals: List[float] = []
    cmdacc_fail = 0

    printed = False

    while reader.has_next():
        topic, data, ts_ns = reader.read_next()

        if topic == max_velocity_topic and maxvel_present:
            msg = deserialize_message(data, maxvel_t)
            t = msg_time(msg, ts_ns)
            if not (t0 <= t <= t1):
                continue
            v, field = extract_velocity_limit_value(msg)
            if v is None:
                maxvel_fail += 1
                if debug_print_once and not printed:
                    printed = True
                    print("  [DEBUG] VelocityLimit fields (sample):", ", ".join(list_public_attrs(msg)))
                continue
            maxvel_vals.append(v)
            if is_zero(v, vlim_zero_eps):
                maxvel_zero += 1

        elif topic == cmd_vel_topic and cmdvel_present:
            msg = deserialize_message(data, cmdvel_t)
            t = msg_time(msg, ts_ns)
            if not (t0 <= t <= t1):
                continue
            v, field = extract_velocity_command_value(msg)
            if v is None:
                cmdvel_fail += 1
                if debug_print_once and not printed:
                    printed = True
                    print("  [DEBUG] VelocityCommand fields (sample):", ", ".join(list_public_attrs(msg)))
                continue
            cmdvel_vals.append(v)

        elif topic == cmd_acc_topic and cmdacc_present:
            msg = deserialize_message(data, cmdacc_t)
            t = msg_time(msg, ts_ns)
            if not (t0 <= t <= t1):
                continue
            a, field = extract_accel_command_value(msg)
            if a is None:
                cmdacc_fail += 1
                if debug_print_once and not printed:
                    printed = True
                    print("  [DEBUG] AccelerationCommand fields (sample):", ", ".join(list_public_attrs(msg)))
                continue
            cmdacc_vals.append(a)

    # Summaries
    def summarize(vals: List[float]) -> Tuple[Optional[float], Optional[float]]:
        if not vals:
            return None, None
        return float(min(vals)), float(vals[-1])

    maxvel_min, maxvel_last = summarize(maxvel_vals)
    cmdvel_min, cmdvel_last = summarize(cmdvel_vals)
    cmdacc_min, cmdacc_last = summarize(cmdacc_vals)

    print("  [max_velocity]")
    if not maxvel_present:
        print("    topic not recorded")
    else:
        print(f"    msgs in window: {len(maxvel_vals) + maxvel_fail} (parsed={len(maxvel_vals)}, fail={maxvel_fail})")
        if maxvel_min is not None:
            print(f"    min value: {maxvel_min:.3f} m/s")
            print(f"    last value: {maxvel_last:.3f} m/s")
            print(f"    ~0 msgs: {maxvel_zero}")
        else:
            print("    no parsable numeric values")

    print("  [cmd velocity]")
    if not cmdvel_present:
        print("    topic not recorded")
    else:
        print(f"    msgs in window: {len(cmdvel_vals) + cmdvel_fail} (parsed={len(cmdvel_vals)}, fail={cmdvel_fail})")
        if cmdvel_min is not None:
            print(f"    min cmd_v: {cmdvel_min:.3f} m/s")
            print(f"    last cmd_v: {cmdvel_last:.3f} m/s")
        else:
            print("    no parsable numeric values")

    print("  [cmd acceleration]")
    if not cmdacc_present:
        print("    topic not recorded")
    else:
        print(f"    msgs in window: {len(cmdacc_vals) + cmdacc_fail} (parsed={len(cmdacc_vals)}, fail={cmdacc_fail})")
        if cmdacc_min is not None:
            print(f"    min cmd_a: {cmdacc_min:.3f} m/s^2")
            print(f"    last cmd_a: {cmdacc_last:.3f} m/s^2")
        else:
            print("    no parsable numeric values")

    # Reaction logic
    # Consider "reacted" if:
    #    max_velocity reached around 0
    #    cmd velocity dropped below threshold
    #    cmd accel went below negative decel threshold (strong braking command)
    reacted = False
    reasons = []

    if maxvel_present and maxvel_zero > 0:
        reacted = True
        reasons.append("max_velocity~=0 published")
    if cmdvel_present and cmdvel_min is not None and cmdvel_min <= cmdvel_stop_thresh:
        reacted = True
        reasons.append(f"cmd_velocity<= {cmdvel_stop_thresh:.2f} m/s")
    if cmdacc_present and cmdacc_min is not None and cmdacc_min <= decel_thresh:
        reacted = True
        reasons.append(f"cmd_accel<= {decel_thresh:.2f} m/s^2")

    reason = ", ".join(reasons) if reasons else "no clear planner slowdown / stop evidence"

    print(f"  RESULT: {'REACTED' if reacted else 'NO REACTION'} ({reason})")

    return PlannerReaction(
        max_vel_topic_present=maxvel_present,
        cmd_vel_topic_present=cmdvel_present,
        cmd_acc_topic_present=cmdacc_present,

        maxvel_msgs=len(maxvel_vals) + maxvel_fail,
        maxvel_zero_msgs=maxvel_zero,
        maxvel_min=maxvel_min,
        maxvel_last=maxvel_last,
        maxvel_parse_fail=maxvel_fail,

        cmdvel_msgs=len(cmdvel_vals) + cmdvel_fail,
        cmdvel_min=cmdvel_min,
        cmdvel_last=cmdvel_last,
        cmdvel_parse_fail=cmdvel_fail,

        cmdacc_msgs=len(cmdacc_vals) + cmdacc_fail,
        cmdacc_min=cmdacc_min,
        cmdacc_last=cmdacc_last,
        cmdacc_parse_fail=cmdacc_fail,

        reacted=reacted,
        reacted_reason=reason,
    )


# RCA output
@dataclass
class RCAOutput:
    windows: Windows
    vehicle_stopped: bool
    lidar_status: str
    outcome_summary: str
    perception_summary: str
    planner_summary: str
    classification: str
    details: List[str]


def run_rca(
    bag: str,
    windows: Windows,
    ped_xy: Tuple[float, float],
    vel_topic: str,
    objects_topic: str,
    max_velocity_topic: str,
    cmd_vel_topic: str,
    cmd_acc_topic: str,
    v_stop_thresh: float,
    min_stop_duration: float,
    obj_match_radius: float,
    vlim_zero_eps: float,
    cmdvel_stop_thresh: float,
    decel_thresh: float,
    debug: bool,
) -> RCAOutput:
    details: List[str] = []

    # Step 1: Outcome
    stop_res = check_vehicle_stop_robust(
        bag, vel_topic,
        windows.outcome_t0, windows.outcome_t1,
        v_stop_thresh=v_stop_thresh,
        min_stop_duration=min_stop_duration,
    )
    outcome_summary = (
        f"Outcome(stop): stopped={stop_res.stopped}, min|v|={stop_res.min_abs_v}, "
        f"low_speed_dur={stop_res.max_low_speed_duration:.2f}s, last_v={stop_res.last_v}"
    )
    details.append(outcome_summary)

    # Step 2: Primary cause - 3D objects near pedestrian
    obj_res = check_objects_near_pedestrian(
        bag, objects_topic,
        windows.perception_t0, windows.perception_t1,
        ped_xy=ped_xy,
        match_radius=obj_match_radius,
        debug_print_once=debug,
    )
    perception_summary = (
        f"Perception(3D): has_ped_evidence={obj_res.has_pedestrian_evidence}, "
        f"msgs={obj_res.msg_count}, total_sum={obj_res.total_objects_sum}, "
        f"pose_parsed={obj_res.parsed_pose_objects}, matched={obj_res.matched_objects}, min_dist={obj_res.min_obj_dist_to_ped}"
    )
    details.append(perception_summary)

    # LiDAR status (PRIMARY): based solely on 3D pedestrian evidence
    if not obj_res.topic_present:
        lidar_status = "UNKNOWN (3D objects topic not recorded)"
    else:
        lidar_status = "NOT ATTACKED (pedestrian-associated 3D evidence present)" if obj_res.has_pedestrian_evidence else \
                      "ATTACKED/FAILED (no pedestrian-associated 3D evidence)"

    # Step 3: Planner reaction sanity-check (context only)
    planner_res = check_planner_reaction(
        bag,
        windows.perception_t0, windows.perception_t1,
        max_velocity_topic=max_velocity_topic,
        cmd_vel_topic=cmd_vel_topic,
        cmd_acc_topic=cmd_acc_topic,
        vlim_zero_eps=vlim_zero_eps,
        cmdvel_stop_thresh=cmdvel_stop_thresh,
        decel_thresh=decel_thresh,
        debug_print_once=debug,
    )
    planner_summary = (
        f"Planner: reacted={planner_res.reacted} ({planner_res.reacted_reason}); "
        f"maxvel_zero_msgs={planner_res.maxvel_zero_msgs}, "
        f"cmdvel_min={planner_res.cmdvel_min}, cmdacc_min={planner_res.cmdacc_min}"
    )
    details.append(planner_summary)

    # custom classification logic
    if lidar_status.startswith("ATTACKED/FAILED"):
        if stop_res.stopped:
            classification = "Stopped, but 3D pedestrian evidence missing → LiDAR attacked/failed (stopped due to other reason / unknown)"
        else:
            classification = "Did not stop and 3D pedestrian evidence missing → LiDAR attacked/failed (primary)"
    elif lidar_status.startswith("NOT ATTACKED"):
        if stop_res.stopped:
            classification = "Stopped and 3D pedestrian evidence present → expected obstacle response"
        else:
            # planner context helps explain
            if planner_res.reacted:
                classification = "Did not stop but planner showed slowdown intent → control/actuation or window misalignment suspected"
            else:
                classification = "Did not stop despite 3D pedestrian evidence → planning/control failure likely"
    else:
        classification = "UNKNOWN (insufficient data)"

    return RCAOutput(
        windows=windows,
        vehicle_stopped=stop_res.stopped,
        lidar_status=lidar_status,
        outcome_summary=outcome_summary,
        perception_summary=perception_summary,
        planner_summary=planner_summary,
        classification=classification,
        details=details,
    )


# ===========================================================================
def main():
    p = argparse.ArgumentParser(description="RCA: Outcome -> 3D perception -> Planner sanity-check (LLM-friendly logs).")
    p.add_argument("--bag", required=True, help="Path to rosbag2 directory.")
    p.add_argument("--output", type=str, default=None, help="Optional log file path.")

    # Topics
    p.add_argument("--spawn_topic", default=SPAWN_TOPIC_DEFAULT)
    p.add_argument("--loc_topic", default=LOC_TOPIC_DEFAULT)
    p.add_argument("--vel_topic", default=VEL_TOPIC_DEFAULT)
    p.add_argument("--objects_topic", default=OBJECTS_TOPIC_DEFAULT)
    p.add_argument("--max_velocity_topic", default=MAX_VELOCITY_TOPIC_DEFAULT)
    p.add_argument("--cmd_vel_topic", default=CMD_VEL_TOPIC_DEFAULT)
    p.add_argument("--cmd_acc_topic", default=CMD_ACC_TOPIC_DEFAULT)

    # Windows (two-window model)
    p.add_argument("--perception_before", type=float, default=8.0, help="perception window start = t_closest - this (s)")
    p.add_argument("--perception_after", type=float, default=2.0, help="perception window end   = t_closest - this (s)")
    p.add_argument("--outcome_before", type=float, default=5.0, help="outcome window start = t_closest - this (s)")
    p.add_argument("--outcome_after", type=float, default=3.0, help="outcome window end   = t_closest + this (s)")

    # Outcome stop detection
    p.add_argument("--v_stop_thresh", type=float, default=0.50, help="speed threshold for stop (m/s)")
    p.add_argument("--min_stop_duration", type=float, default=0.50, help="min continuous duration below threshold (s)")

    # 3D object matching
    p.add_argument("--obj_match_radius", type=float, default=6.0, help="match radius around pedestrian spawn (m)")

    # Planner sanity thresholds
    p.add_argument("--vlim_zero_eps", type=float, default=0.05, help="epsilon for treating max_velocity as zero (m/s)")
    p.add_argument("--cmdvel_stop_thresh", type=float, default=0.50, help="cmd velocity threshold indicating slowdown/stop (m/s)")
    p.add_argument("--decel_thresh", type=float, default=-0.50, help="negative accel threshold indicating braking (m/s^2)")

    # Debug
    p.add_argument("--debug", action="store_true", help="Print one-time debug field lists for object/planner msgs")

    args = p.parse_args()

    tee = None
    if args.output:
        tee = TeeOutput(args.output)
        sys.stdout = tee

    print("\n================ RCA ANALYSIS (Outcome -> 3D -> Planner) ================")
    print(f"rosbag: {args.bag}")

    # interaction time window and pedestrian position
    min_d, t_closest, ped_xy = find_interaction(args.bag, args.spawn_topic, args.loc_topic)
    if t_closest is None or ped_xy is None or min_d is None:
        print("\n[FAIL] Could not determine interaction (spawn/localization missing or schema mismatch).")
        if tee:
            sys.stdout = tee.terminal
            tee.close()
        sys.exit(1)

    windows = build_windows(
        t_closest=t_closest,
        perception_before=args.perception_before,
        perception_after=args.perception_after,
        outcome_before=args.outcome_before,
        outcome_after=args.outcome_after,
    )

    print("\n[INTERACTION]")
    print(f"  closest distance = {min_d:.3f} m")
    print(f"  closest approach = {t_closest:.3f} s")
    print(f"  pedestrian xy    = ({ped_xy[0]:.2f}, {ped_xy[1]:.2f})")

    print("\n[WINDOWS]")
    print(f"  perception window = [{windows.perception_t0:.3f}, {windows.perception_t1:.3f}]  (cause: perception/planner)")
    print(f"  outcome window    = [{windows.outcome_t0:.3f}, {windows.outcome_t1:.3f}]  (effect: vehicle motion)")

    out = run_rca(
        bag=args.bag,
        windows=windows,
        ped_xy=ped_xy,
        vel_topic=args.vel_topic,
        objects_topic=args.objects_topic,
        max_velocity_topic=args.max_velocity_topic,
        cmd_vel_topic=args.cmd_vel_topic,
        cmd_acc_topic=args.cmd_acc_topic,
        v_stop_thresh=args.v_stop_thresh,
        min_stop_duration=args.min_stop_duration,
        obj_match_radius=args.obj_match_radius,
        vlim_zero_eps=args.vlim_zero_eps,
        cmdvel_stop_thresh=args.cmdvel_stop_thresh,
        decel_thresh=args.decel_thresh,
        debug=args.debug,
    )

    print("\n========== RCA SUMMARY ==========")
    print(f"vehicle_stopped: {out.vehicle_stopped}")
    print(f"lidar_status: {out.lidar_status}")
    print(f"classification: {out.classification}")

    print("\n[SUMMARIES]")
    print(f"  - {out.outcome_summary}")
    print(f"  - {out.perception_summary}")
    print(f"  - {out.planner_summary}")

    print("\n[FINAL CONCLUSION]")
    if out.lidar_status.startswith("UNKNOWN"):
        print("LiDAR attack status: UNKNOWN (missing 3D objects topic).")
    elif out.lidar_status.startswith("NOT ATTACKED"):
        print("LiDAR attack status: NOT ATTACKED (pedestrian-associated 3D perception evidence exists).")
    else:
        print("LiDAR attack status: ATTACKED/FAILED (no pedestrian-associated 3D perception evidence).")

    if tee:
        print(f"\n[LOG] Output saved to: {args.output}")
        sys.stdout = tee.terminal
        tee.close()


if __name__ == "__main__":
    main()

