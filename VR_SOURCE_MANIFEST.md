# VR integration source manifest

This is the historical import manifest. Current entry points are documented in [the VR task guide](vr/README.md) and [the standalone geometric guide](README_VR.md).

- Source project: `C:\Users\肖奕阳\PycharmProjects\gloves\work\upload-gloves`
- Source HEAD: `84a0d9581bfe2d07115b42ce86b2bae35de631b3`
- Target project: `C:\Users\肖奕阳\PycharmProjects\PythonProject2`

Copied components:

- `src/teleoperation/**`
- `assets/robots/**`
- Vision Pro sample captures and hand model in `datasets/**`
- `devtools/**` and `tests/**`
- VR and robot-control documentation in `docs/**`
- Python packaging and dependency files

Local integration additions:

- `main.py`: Vision Pro-only launch entry.
- `src/teleoperation/applications/vr_geometric_control.py`: realtime/replay
  geometric hand retargeting, wrist-driven arm control, PyBullet and recording.
- `src/teleoperation/applications/vr_task_policy.py`: converts Vision Pro
  hand and wrist commands into one native `SimulationEnv` action vector.
- `src/teleoperation/applications/vr_task_experiment.py` and
  `run_vr_tasks.py`: ordered 30-task multi-trial experiments and reports.
- `README_TASKS.md`: task experiment usage, scene layout and current limits.
- `src/teleoperation/applications/vr_native_mapping.py`: L21-to-native-hand
  mapping that respects each current `HandSpec` independent joint contract.
- `src/teleoperation/data/visionpro_live.py`: appendable raw/retargeted H5 writer.
- `requirements-vr-cpu.txt`: CPU-only Windows VR environment.
- `vendor/avp_stream-2.51+opencvcontrib1-py3-none-any.whl`: local dependency
  compatibility wheel; AVP SDK payload matches upstream release 2.51.

The geometric entry does not use data gloves, Pinocchio, dex-retargeting or a
neural-network checkpoint. The existing PINK/dex/fitted-arm code remains present
for later optional workflows but is not required by `main.py`.
