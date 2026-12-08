"""PyCharm one-click Vision Pro-only entry point.

Run without arguments and enter the address shown by Tracking Streamer.
For offline verification, configure:
--input-h5 outputs/tmp_probe/fake_vr.h5 --headless --frames 60
"""

from teleoperation.applications.vr_geometric_control import main


if __name__ == "__main__":
    raise SystemExit(main())
