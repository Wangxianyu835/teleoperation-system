"""PyCharm one-click Vision Pro-only entry point.

Run without arguments and enter the address shown by Tracking Streamer.
For offline verification, configure:
--input-h5 datasets/raw/visionpro_hand_arm_20261012_215137_live.h5 --headless --frames 120
"""

from teleoperation.applications.vr_geometric_control import main


if __name__ == "__main__":
    raise SystemExit(main())
