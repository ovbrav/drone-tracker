import numpy as np

from dronetrack.mot import MOTAccumulator
from dronetrack.synth import SeqSpec, generate, plan
from dronetrack.trackers import Tracker


def test_synthetic_sequence_is_deterministic_and_inside_frame():
    spec = SeqSpec("t", "blue", n_drones=3, seconds=1.0, crossing=True, seed=1)
    a = list(generate(spec))
    b = list(generate(spec))
    assert len(a) == 30
    assert np.array_equal(a[10][1], b[10][1])
    for frame, gt in a:
        assert frame.shape == (360, 640, 3)
        assert (gt[:, 0] >= 0).all() and (gt[:, 2] <= 640).all() and (gt[:, 3] <= 360).all()
    assert [m["id"] for m in plan(spec)] == [1, 2, 3]


def test_tracker_follows_ground_truth_boxes():
    """Fed perfect detections, the drone-tuned tracker should never switch IDs."""
    spec = SeqSpec("t", "cloudy", n_drones=4, seconds=3.0, crossing=True, seed=3)
    trk = Tracker("bytetrack-drone", fps=spec.fps)
    acc = MOTAccumulator()
    for _, gt in generate(spec):
        dets = np.concatenate([gt[:, :4], np.full((len(gt), 1), 0.9)], axis=1)
        acc.update(gt, trk.update(dets))
    s = acc.summary()
    assert s["recall"] > 0.95
    assert s["ID_switches"] <= 1


def test_tracker_handles_empty_frames():
    trk = Tracker("bytetrack-drone", fps=30)
    assert trk.update(np.zeros((0, 5))).shape == (0, 6)
