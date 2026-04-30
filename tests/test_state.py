from __future__ import annotations

from whisperbrief.state import Chunk, RollingState


def test_add_chunk_populates_all_three_views():
    state = RollingState(recent_context_chunks=4)
    state.start()
    for i in range(6):
        state.add_chunk(Chunk(seq=i, t_start=i * 30.0, t_end=(i + 1) * 30.0, text=f"c{i}"))
    assert len(state.all_chunks_view()) == 6
    assert len(state.recent_view()) == 4  # capped
    assert len(state.pending) == 6  # untaken


def test_take_pending_drains():
    state = RollingState(recent_context_chunks=4)
    state.add_chunk(Chunk(seq=0, t_start=0, t_end=30, text="a"))
    out = state.take_pending()
    assert len(out) == 1
    assert state.take_pending() == []


def test_reset_wipes_all_state():
    state = RollingState(recent_context_chunks=4)
    state.start()
    state.add_chunk(Chunk(seq=0, t_start=0, t_end=30, text="a"))
    state.update_anchor("anchor", "facts")
    state.reset()
    assert state.all_chunks_view() == []
    assert state.recent_view() == []
    assert state.pending == []
    assert state.anchor_md == ""
    assert state.facts_rendered_md == ""
    assert state.iter_count == 0
    assert state.status == "STOPPED"
