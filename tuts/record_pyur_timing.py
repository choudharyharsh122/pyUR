#!/usr/bin/env python3
"""Record ROS joint-state publication intervals and PyBullet step timings."""

import argparse
import csv
from pathlib import Path
from threading import Lock
import time

import rospy
from sensor_msgs.msg import JointState
from std_msgs.msg import Float64MultiArray


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, help="Output CSV path")
    args = parser.parse_args(rospy.myargv()[1:])
    path = args.out or Path(__file__).resolve().parent / "timing" / f"pyur_timing_{time.time_ns()}.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    rospy.init_node("record_pyur_timing", anonymous=True)
    use_sim_time = rospy.get_param("/use_sim_time", False)
    if use_sim_time:
        rospy.logwarn("ROS simulation time is enabled. Joint-state intervals will use wall-clock arrival times.")

    lock = Lock()
    previous = {}
    with path.open("x", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["stream", "time_source", "timestamp_s", "interval_ms",
                         "pybullet_step_ms", "pyur_callback_ms"])

        def record(kind, clock, timestamp, step_ms=None, callback_ms=None):
            with lock:
                if stream.closed:
                    return
                last = previous.get((kind, clock))
                previous[kind, clock] = timestamp
                interval = (timestamp - last) * 1000 if last is not None and timestamp > last else None
                writer.writerow([kind, clock, timestamp, interval, step_ms, callback_ms])

        def joint_state(message):
            stamp = message.header.stamp
            if use_sim_time or not stamp.to_nsec():
                record("joint_state", "arrival_wall", time.perf_counter())
            else:
                record("joint_state", "ros_header_wall", stamp.to_sec())

        def physics_step(message):
            if len(message.data) == 3:
                timestamp, step_ms, callback_ms = message.data
                record("physics_step", "pyur_wall", timestamp, step_ms, callback_ms)

        subscribers = [
            rospy.Subscriber("/robot/joint_states", JointState, joint_state, queue_size=500),
            rospy.Subscriber("/bullet_ros/step_timing", Float64MultiArray, physics_step, queue_size=500),
        ]
        rospy.loginfo("PyUR timing CSV: %s", path.resolve())
        try:
            rospy.spin()
        finally:
            for subscriber in subscribers:
                subscriber.unregister()
            with lock:
                stream.close()


if __name__ == "__main__":
    main()
