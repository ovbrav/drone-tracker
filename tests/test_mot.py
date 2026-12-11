import numpy as np
import pytest

from dronetrack.mot import MOTAccumulator, iou_matrix, merge


def box(x, y, i, s=10):
    return [x, y, x + s, y + s, i]


def test_iou_matrix():
    a = np.array([[0, 0, 10, 10]], float)
    b = np.array([[0, 0, 10, 10], [5, 0, 15, 10], [20, 20, 30, 30]], float)
    assert iou_matrix(a, b) == pytest.approx(np.array([[1.0, 1 / 3, 0.0]]))


def test_perfect_tracking():
    acc = MOTAccumulator()
    for t in range(10):
        acc.update(np.array([box(t, 0, 1), box(50, t, 2)]), np.array([box(t, 0, 7), box(50, t, 9)]))
    s = acc.summary()
    assert s["MOTA"] == 1 and s["IDF1"] == 1 and s["ID_switches"] == 0 and s["IDs_per_drone"] == 1


def test_id_swap_counts_switches_and_hurts_idf1():
    acc = MOTAccumulator()
    for t in range(10):
        p = (7, 9) if t < 5 else (9, 7)  # tracker swaps the two IDs halfway
        acc.update(np.array([box(0, 0, 1), box(50, 0, 2)]), np.array([box(0, 0, p[0]), box(50, 0, p[1])]))
    s = acc.summary()
    assert s["ID_switches"] == 2
    assert s["IDF1"] == pytest.approx(0.5)
    assert s["MOTA"] == pytest.approx(1 - 2 / 20)


def test_misses_and_false_positives():
    acc = MOTAccumulator()
    acc.update(np.array([box(0, 0, 1)]), np.zeros((0, 5)))
    acc.update(np.zeros((0, 5)), np.array([box(0, 0, 3)]))
    s = acc.summary()
    assert s["recall"] == 0 and s["MOTA"] == pytest.approx(1 - 2 / 1)


def test_merge_keeps_sequences_separate():
    a, b = MOTAccumulator(), MOTAccumulator()
    for _t in range(4):
        a.update(np.array([box(0, 0, 1)]), np.array([box(0, 0, 1)]))
        b.update(np.array([box(0, 0, 1)]), np.array([box(0, 0, 1)]))
    s = merge([a.summary(), b.summary()], [a, b])
    assert s["gt_drones"] == 2 and s["IDF1"] == 1
