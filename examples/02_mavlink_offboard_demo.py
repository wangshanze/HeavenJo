"""HeavenJo Universal pymavlink Offboard Demo.

Works with IDENTICAL code against:
  1. HeavenJo Desktop App (built-in Virtual PX4 UDP 14540)
  2. WSL2 / Linux PX4 SITL (UDP 14540)
  3. Real PX4 Flight Controller (change URL to `/dev/ttyTHS1` or `COMx`)

Usage:
    python examples/02_mavlink_offboard_demo.py --url udpin:0.0.0.0:14540
"""

from __future__ import annotations

import argparse
import time

import numpy as np

from heavenjo.core.frames import GRAVITY
from heavenjo.mavlink import HeavenJoMavlinkClient


def main() -> None:
    parser = argparse.ArgumentParser(description="HeavenJo pymavlink offboard demo")
    parser.add_argument("--url", default="udpin:0.0.0.0:14540", help="MAVLink endpoint (UDP or serial)")
    parser.add_argument("--airframe", default="x500", choices=["x500", "iris"])
    args = parser.parse_args()

    client = HeavenJoMavlinkClient(args.url, airframe=args.airframe)
    print(f"Connecting to {args.url} ...")
    if not client.connect(timeout_s=10.0):
        raise SystemExit("Timed out waiting for PX4 heartbeat.")
    print("Connected! Taking off to 1.5m ...")

    ok = client.takeoff_and_hover(alt_m=1.5, hold_s=1.0)
    print(f"Hover reached: {ok} | pos={client.get_telemetry().pos_ned.round(2)}")

    # 1. Position waypoint
    print("Flying POSITION waypoint [3.0, 0.0, -1.5] ...")
    for _ in range(120):
        client.send_position_ned(np.array([3.0, 0.0, -1.5]), yaw_rad=0.0)
        time.sleep(0.02)

    # 2. Velocity segment
    print("Flying VELOCITY [0.0, 1.2, 0.0] m/s for 1.5s ...")
    for _ in range(75):
        client.send_velocity_ned(np.array([0.0, 1.2, 0.0]), yaw_rate_rad_s=0.3)
        time.sleep(0.02)

    # 3. CTBR brief hover & gentle roll maneuver
    print("Testing CTBR control (specific thrust + body rates) for 0.8s ...")
    for _ in range(40):
        client.send_ctbr(GRAVITY, 0.15, 0.0, 0.0)
        time.sleep(0.02)

    print("Switching to HOLD and closing.")
    client.set_hold_mode()
    time.sleep(0.5)
    client.close()


if __name__ == "__main__":
    main()
