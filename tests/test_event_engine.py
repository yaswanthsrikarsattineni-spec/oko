from wardrl.event_engine import EventEngine


def test_ordering_by_time_then_priority_then_seq():
    eng = EventEngine()
    out = []
    eng.schedule(10, lambda: out.append("a"), priority=5)
    eng.schedule(10, lambda: out.append("b"), priority=0)  # higher priority
    eng.schedule(5, lambda: out.append("c"))
    eng.run_until(20)
    assert out == ["c", "b", "a"]


def test_cancel():
    eng = EventEngine()
    fired = []
    h = eng.schedule(10, lambda: fired.append("x"))
    h.cancel()
    eng.run_until(20)
    assert fired == []


def test_past_schedule_raises():
    eng = EventEngine()
    eng.run_until(100)
    try:
        eng.schedule(50, lambda: None)
        assert False, "expected ValueError"
    except ValueError:
        pass


def test_now_advances_even_if_no_events():
    eng = EventEngine()
    eng.run_until(500)
    assert eng.now_us == 500