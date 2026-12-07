"""Find a target-hand pose whose thumb and selected fingertip actually meet."""
from __future__ import annotations

import numpy as np


_CACHE = {}
_FINGER_TIPS = {"thumb": 0, "index": 1, "middle": 2}
_FOUR_FINGERS = ("index", "middle", "ring", "pinky")


def normalized_finger_closure(spec, positions):
    """Return the weakest four-finger excursion from the open reference.

    A pinch closes one finger and must not be mistaken for a fist.  The lower
    quartile therefore treats a one-finger pinch as open while a closed four-
    finger hand raises all four values together.
    """
    values = np.asarray(positions, dtype=np.float64)
    bounds = spec.bounds
    if values.shape != (spec.dof,):
        raise ValueError("Finger closure requires one independent position vector")
    reference = spec.q_reference
    spans = np.maximum(bounds[:, 1] - bounds[:, 0], 1e-9)
    selected = [
        index for index, name in enumerate(spec.independent_joint_names)
        if any(finger in name.lower() for finger in _FOUR_FINGERS)
    ]
    if not selected:
        return 0.0
    excursion = np.abs(values[selected] - reference[selected]) / spans[selected]
    return float(np.clip(np.percentile(excursion, 25), 0.0, 1.0))


def normalized_joint_closure(spec, positions, finger):
    """Return one named finger's largest normalized joint excursion."""
    if finger not in _FOUR_FINGERS:
        return 0.0
    values = np.asarray(positions, dtype=np.float64)
    bounds = spec.bounds
    if values.shape != (spec.dof,):
        raise ValueError("Finger closure requires one independent position vector")
    reference = spec.q_reference
    spans = np.maximum(bounds[:, 1] - bounds[:, 0], 1e-9)
    selected = [
        index for index, name in enumerate(spec.independent_joint_names)
        if finger in name.lower()
    ]
    if not selected:
        return 0.0
    excursion = np.abs(values[selected] - reference[selected]) / spans[selected]
    return float(np.clip(excursion.max(), 0.0, 1.0))


def independent_pinch_pose(spec, finger="index", *, steps=350,
                           tolerance_m=0.001, target_gap_m=0.0):
    """Return bounded independent joints minimizing thumb-to-finger distance.

    Dex optimizes all target fingertips together.  On the H1-2 and GR1-T2
    geometries that objective can leave the thumb and index more than 40 mm
    apart even when the operator's fingertips touch.  This function is used
    only for an explicit detected pinch, adding a target-space contact
    constraint while the object remains governed by ordinary physics.
    """
    if finger not in _FINGER_TIPS or finger == "thumb":
        raise ValueError("Pinch contact finger must be index or middle")
    if not np.isfinite(float(steps)) or int(steps) < 1:
        raise ValueError("Pinch optimization steps must be positive")
    target_gap_m = float(target_gap_m)
    if not np.isfinite(target_gap_m) or target_gap_m < 0.0:
        raise ValueError("Pinch target gap must be finite and non-negative")
    key = (spec.hand_model, spec.side, spec.spec_hash, finger, target_gap_m)
    cached = _CACHE.get(key)
    if cached is not None:
        return cached.copy()

    import torch
    from teleoperation.retargeting.hand.hand_model import (
        DifferentiableHandModel,
    )

    model = DifferentiableHandModel(spec)
    bounds = spec.bounds
    low = torch.as_tensor(bounds[:, 0], dtype=torch.float64)
    high = torch.as_tensor(bounds[:, 1], dtype=torch.float64)
    middle = (low + high) / 2.0
    reference = torch.as_tensor(spec.q_reference, dtype=torch.float64)
    seeds = torch.stack((
        reference,
        middle,
        low,
        high,
        0.3 * low + 0.7 * high,
    ))
    unit = ((seeds - low) / (high - low) * 2.0 - 1.0).clamp(-0.999, 0.999)
    raw = torch.nn.Parameter(torch.atanh(unit))
    optimizer = torch.optim.Adam((raw,), lr=0.05)
    target_index = _FINGER_TIPS[finger]
    frames = (spec.root_link, spec.tip_frames[0],
              spec.tip_frames[target_index])

    for _ in range(int(steps)):
        optimizer.zero_grad()
        positions = low + (torch.tanh(raw) + 1.0) / 2.0 * (high - low)
        tips = model.positions(positions, frames)
        gaps = torch.linalg.norm(tips[:, 1] - tips[:, 2], dim=-1)
        ((gaps - target_gap_m) ** 2).sum().backward()
        optimizer.step()

    with torch.no_grad():
        positions = low + (torch.tanh(raw) + 1.0) / 2.0 * (high - low)
        tips = model.positions(positions, frames)
        gaps = torch.linalg.norm(tips[:, 1] - tips[:, 2], dim=-1)
        best = int(torch.argmin(torch.abs(gaps - target_gap_m)))
        result = positions[best].detach().cpu().numpy()
        gap_m = float(gaps[best])
    gap_error_m = abs(gap_m - target_gap_m)
    if gap_error_m > float(tolerance_m):
        raise RuntimeError(
            "Could not find a %s pinch pose at %.3f mm +/- %.3f mm for %s/%s "
            "(best %.3f mm)" % (
                finger, target_gap_m * 1000.0, float(tolerance_m) * 1000.0,
                spec.hand_model, spec.side, gap_m * 1000.0))
    # The optimizer only constrains the thumb and selected finger.  Keep the
    # other fingers at their neutral targets so an index pinch cannot curl the
    # middle/ring/pinky fingers as a side effect.
    for index, name in enumerate(spec.independent_joint_names):
        lower = name.lower()
        if "thumb" not in lower and finger not in lower:
            result[index] = spec.q_reference[index]
    result.setflags(write=False)
    _CACHE[key] = result
    return result.copy()


def pinch_pose_center(spec, positions, finger="index"):
    """Return the midpoint between thumb/finger tips in the palm frame."""
    if finger not in _FINGER_TIPS or finger == "thumb":
        raise ValueError("Pinch center finger must be index or middle")
    values = np.asarray(positions, dtype=np.float64)
    if values.shape != (spec.dof,) or not np.isfinite(values).all():
        raise ValueError("Pinch center requires one finite independent pose")
    import torch
    from teleoperation.retargeting.hand.hand_model import (
        DifferentiableHandModel,
    )

    model = DifferentiableHandModel(spec)
    target = _FINGER_TIPS[finger]
    tips = model.positions(
        torch.tensor(values[None], dtype=torch.float64),
        (spec.root_link, spec.tip_frames[0], spec.tip_frames[target]),
    ).detach().cpu().numpy()[0]
    return 0.5 * (tips[1] + tips[2])


def independent_fist_pose(spec):
    """Return a full four-finger fist without a thumb/index pinch."""
    key = (spec.hand_model, spec.side, spec.spec_hash, "fist")
    cached = _CACHE.get(key)
    if cached is not None:
        return cached.copy()

    if spec.hand_model == "h1_2":
        # H1-2's previous fist was grown from the thumb/index pinch pose, so the
        # thumb stayed parked against the index even after the other fingers
        # curled.  A true fist curls all four finger chains to their stops and
        # keeps the thumb on the opposite yaw stop with minimal pitch.  The
        # verified PyBullet separation to the index is about 9 mm.
        result = np.asarray(spec.q_reference, dtype=np.float64).copy()
        for index, name in enumerate(spec.independent_joint_names):
            lower = name.lower()
            if any(finger in lower for finger in
                   ("index", "middle", "ring", "pinky")):
                result[index] = spec.bounds[index, 1]
            elif "thumb_proximal_yaw" in lower:
                result[index] = min(1.2, float(spec.bounds[index, 1]))
            elif "thumb_proximal_pitch" in lower:
                result[index] = float(spec.bounds[index, 0])
        result.setflags(write=False)
        _CACHE[key] = result
        return result.copy()

    result = independent_pinch_pose(spec, "index").copy()
    reference = spec.q_reference
    bounds = spec.bounds
    for index, name in enumerate(spec.independent_joint_names):
        lower = name.lower()
        if ("thumb" in lower or "index" in lower
                or not any(finger in lower for finger in
                           ("middle", "ring", "pinky"))):
            continue
        # Preserve the verified thumb/index contact and close the remaining
        # fingers in the direction selected by the pinch solution.
        result[index] = (bounds[index, 1] if result[index] >= reference[index]
                         else bounds[index, 0])
    result.setflags(write=False)
    _CACHE[key] = result
    return result.copy()


def independent_sphere_cage_pose(spec, radius=0.03):
    """Return a contact-validated tripod pose and its palm-frame sphere center.

    The H1-2 thumb cannot reproduce a human opposition across the whole palm.
    The useful contact set for a 30 mm sphere therefore uses the thumb
    intermediate/distal pads together with the index proximal/intermediate
    pads.  This pose was selected in the actual PyBullet collision model: four
    distinct hand links remain in contact with the sphere under gravity without
    creating a hand-object constraint.

    Coordinates are in the right-hand base link frame.  Other morphologies need
    their own contact search; returning the H1-2 pose for them would be invalid.
    """
    if not np.isfinite(float(radius)) or float(radius) <= 0.0:
        raise ValueError("Sphere radius must be positive and finite")
    if spec.hand_model != "h1_2" or spec.side != "right":
        raise ValueError("Sphere cage pose is currently calibrated for H1-2/right")
    if abs(float(radius) - 0.03) > 0.005:
        raise ValueError("H1-2 right sphere cage currently supports radius 0.03 +/- 0.005 m")
    # Keep index and middle clearly separated instead of collapsing both
    # fingertips into a pinch-sized cluster.
    positions = np.array(
        [0.478, 0.263, 1.104, 0.268, 0.0, 0.244], dtype=np.float64)
    center = np.array([-0.0393, -0.143, -0.0328], dtype=np.float64)
    positions.setflags(write=False)
    center.setflags(write=False)
    return positions.copy(), center.copy()
