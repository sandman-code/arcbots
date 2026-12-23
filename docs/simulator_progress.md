# Simulator progress

| Milestone | State | Check |
|---|---|---|
| M1 Assemble two robots | done | `pytest tests/test_catalog.py tests/test_assembly.py` |
| M2 Drive through ground contact | done | `pytest tests/test_drive.py` |
| M3 CAD swap and impacts | done | `pytest tests/test_assembly.py tests/test_battle.py` |
| M4 Playable and reproducible | done, except below | `pytest tests/test_match.py` |
| M5 Validate and hand off | done | commands in the README |

Not verified: driving by hand in the visible window. The window was rendered off-screen and its
loop and key mapping were tested, but nobody has judged how it feels to drive.

Remaining: hardware measurements (see calibration.md), then replacing synthetic values.
