from pathlib import Path

from bed.common.detections import Detection, load_detections, read_legacy_text_log, read_jsonl, write_jsonl


def _sample_detections():
    return [
        Detection(frame=0, cls=0, x1=1.0, y1=2.0, x2=3.0, y2=4.0, conf=0.9),
        Detection(frame=1, cls=0, x1=1.5, y1=2.5, x2=3.5, y2=4.5, conf=0.8, embedding=[0.1, 0.2]),
    ]


def test_jsonl_round_trip(tmp_path: Path):
    path = tmp_path / "dets.jsonl"
    write_jsonl(_sample_detections(), path)
    loaded = read_jsonl(path)
    assert loaded == _sample_detections()


def test_load_detections_autodetects_jsonl(tmp_path: Path):
    path = tmp_path / "dets.jsonl"
    write_jsonl(_sample_detections(), path)
    assert load_detections(path) == _sample_detections()


def test_legacy_text_log_parsing(tmp_path: Path):
    path = tmp_path / "legacy.txt"
    path.write_text("0:0,1.0,2.0,3.0,4.0,0.900;0,10,20,30,40,0.500\n1:\n2:0,5,6,7,8,0.250\n")

    detections = read_legacy_text_log(path)
    assert len(detections) == 3
    assert detections[0].frame == 0 and detections[0].conf == 0.9
    assert detections[1].frame == 0 and detections[1].x1 == 10
    assert detections[2].frame == 2 and detections[2].conf == 0.25


def test_load_detections_autodetects_legacy_format(tmp_path: Path):
    path = tmp_path / "legacy.txt"
    path.write_text("0:0,1.0,2.0,3.0,4.0,0.900\n")
    loaded = load_detections(path)
    assert len(loaded) == 1
    assert loaded[0].conf == 0.9
