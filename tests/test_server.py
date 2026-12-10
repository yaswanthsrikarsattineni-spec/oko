from wardrl.event_engine import EventEngine
from wardrl.server import Server
from wardrl.types import Message, MsgType


def test_dedup_and_freshness():
    eng = EventEngine()
    srv = Server(eng, "run1", receipt_delay_us=100)
    msg = Message(run_id="run1", gateway_id=1, message_id=10, stream_ids=(1, 2),
                  msg_type=MsgType.ROUTINE, generation_time_us=500,
                  capture_time_us=500, payload_bits=512)
    rec1 = srv.intake(msg)
    rec2 = srv.intake(msg)
    assert rec1.duplicate is False
    assert rec2.duplicate is True
    assert srv.freshness_us(1, 1000) == 500
    assert srv.freshness_us(2, 1000) == 500


def test_late_message_does_not_refresh_freshness():
    eng = EventEngine()
    srv = Server(eng, "run1", receipt_delay_us=100)
    msg_new = Message(run_id="run1", gateway_id=1, message_id=1, stream_ids=(3,),
                     msg_type=MsgType.ROUTINE, generation_time_us=5000,
                     capture_time_us=5000, payload_bits=512)
    msg_old = Message(run_id="run1", gateway_id=1, message_id=2, stream_ids=(3,),
                     msg_type=MsgType.ROUTINE, generation_time_us=2000,
                     capture_time_us=2000, payload_bits=512)
    srv.intake(msg_new)
    srv.intake(msg_old)
    assert srv.streams[3].last_generation_us == 5000


def test_freshness_default_when_never_observed():
    eng = EventEngine()
    srv = Server(eng, "run1", receipt_delay_us=100)
    assert srv.freshness_us(99, 1000) == 1000