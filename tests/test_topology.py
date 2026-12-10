from wardrl import topology


def test_counts_and_streams(cfg):
    t = topology.build(cfg)
    assert len(t["patients"]) == 30
    assert len(t["aps"]) == 3
    assert len(t["ris"]) == 2
    assert sum(len(p.streams) for p in t["patients"]) == 120
    for p in t["patients"]:
        assert len(p.streams) == 4


def test_association(cfg):
    t = topology.build(cfg)
    assoc = t["association"]
    assert {k: len(v) for k, v in assoc.items()} == {1: 10, 2: 10, 3: 10}
    assert assoc[1] == list(range(1, 6)) + list(range(16, 21))
    assert assoc[2] == list(range(6, 11)) + list(range(21, 26))
    assert assoc[3] == list(range(11, 16)) + list(range(26, 31))


def test_patient_8_fixture(cfg):
    t = topology.build(cfg)
    p8 = next(p for p in t["patients"] if p.id == 8)
    assert p8.gateway == (10.0, 2.3, 1.0)
    assert p8.ap_id == 2


def test_writer_rotation():
    assert topology.writer_rotation(0) == {1: 1, 2: 2}
    assert topology.writer_rotation(1) == {1: 2, 2: 3}
    assert topology.writer_rotation(2) == {1: 3, 2: 1}
    assert topology.writer_rotation(3) == topology.writer_rotation(0)