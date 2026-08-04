from bed.common.geometry import contains_point, distance, iou


def test_iou_identical_boxes_is_one():
    box = (0.0, 0.0, 10.0, 10.0)
    assert iou(box, box) == 1.0


def test_iou_disjoint_boxes_is_zero():
    assert iou((0.0, 0.0, 10.0, 10.0), (20.0, 20.0, 30.0, 30.0)) == 0.0


def test_iou_partial_overlap():
    a = (0.0, 0.0, 10.0, 10.0)
    b = (5.0, 5.0, 15.0, 15.0)
    # intersection = 5x5=25, union = 100+100-25=175
    assert abs(iou(a, b) - 25 / 175) < 1e-9


def test_contains_point():
    box = (0.0, 0.0, 10.0, 10.0)
    assert contains_point(box, (5.0, 5.0))
    assert not contains_point(box, (15.0, 5.0))


def test_distance():
    assert distance((0.0, 0.0), (3.0, 4.0)) == 5.0
