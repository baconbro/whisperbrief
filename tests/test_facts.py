from __future__ import annotations

from whisperbrief.summarizer.facts import ActionItem, FactsSidecar, parse_facts_json


def test_decisions_dedup_normalized():
    f = FactsSidecar()
    assert f.merge_decisions(["Ship Q3 by Friday."]) == 1
    assert f.merge_decisions(["ship q3 by friday"]) == 0  # normalized dup
    assert f.merge_decisions(["Ship Q4 by Friday."]) == 1
    assert len(f.decisions) == 2


def test_action_items_dedup_owner_and_task_prefix():
    f = FactsSidecar()
    # Same owner (case-insensitive), identical first 8 normalized words → deduped.
    # The dedup key is (lowercased_owner, first 8 words of task).
    f.merge_action_items([ActionItem(owner="Alice", task="draft the design doc for the new auth flow")])
    f.merge_action_items([ActionItem(owner="alice", task="draft the design doc for the new auth flow tomorrow")])
    assert len(f.action_items) == 1

    # Diverging early words → not deduped
    f.merge_action_items([ActionItem(owner="Alice", task="ship the design doc for the new auth flow")])
    assert len(f.action_items) == 2

    # Different owner → not deduped
    f.merge_action_items([ActionItem(owner="Bob", task="draft the design doc for the new auth flow")])
    assert len(f.action_items) == 3


def test_action_item_due_filled_in_from_later_mention():
    f = FactsSidecar()
    f.merge_action_items([ActionItem(owner="Bob", task="deploy staging cluster")])
    f.merge_action_items(
        [ActionItem(owner="Bob", task="deploy staging cluster", due="Friday")]
    )
    assert len(f.action_items) == 1
    assert f.action_items[0].due == "Friday"


def test_render_md_omits_empty_sections():
    f = FactsSidecar()
    f.merge_decisions(["Approved budget."])
    md = f.render_md()
    assert "Decisions" in md
    assert "Action items" not in md
    assert "Open questions" not in md


def test_action_items_table_pipe_escaped():
    f = FactsSidecar()
    f.merge_action_items([ActionItem(owner="Carol", task="fix bug | edge case", due="")])
    table = f.render_action_items_table()
    assert "fix bug \\| edge case" in table


def test_clear_resets_all_state():
    f = FactsSidecar()
    f.merge_decisions(["x"])
    f.merge_action_items([ActionItem(owner="a", task="t")])
    f.clear()
    assert not f.decisions
    assert not f.action_items
    # And: re-adding the same items now works (hashes were cleared)
    assert f.merge_decisions(["x"]) == 1


def test_parse_facts_json_tolerates_code_fences():
    raw = """```json
    {
      "decisions": ["d1"],
      "action_items": [{"owner": "A", "task": "t", "due": ""}],
      "open_questions": [],
      "key_numbers": []
    }
    ```"""
    decisions, actions, qs, ns = parse_facts_json(raw)
    assert decisions == ["d1"]
    assert actions[0].owner == "A"
    assert actions[0].task == "t"


def test_parse_facts_json_handles_garbage_gracefully():
    decisions, actions, qs, ns = parse_facts_json("nonsense not json")
    assert (decisions, actions, qs, ns) == ([], [], [], [])
