# v0.23: advisory local Muse UI planner
- Default: replay synthetic categorical gameplay/menu observations; never sends OSC.
- `python -B -X utf8 ui_autonomy.py --planner rules` verifies the deterministic selection path.
- `python -B -X utf8 ui_autonomy.py --planner muse` invokes only the existing loopback Muse completion endpoint; it does not start or stop services.
- Live execution requires current owner-present, Invite-only solo, teacher HUD calibration, healthy foreground VRChat, OSC ownership, a cooperative lease, both stop latches clear. Opt-in flags are required; no background auto-start.
- Model output constrained to OPEN_QUICK_MENU, CLOSE_QUICK_MENU, OBSERVE, WAIT, with role-specific allowlist. No coordinates, arbitrary keys, OCR text, shell instructions, or model-generated APIs. Recapture after inference, compare role/epoch/PID/session generation, check deadline and stop, verify output role; no blind retries. Rules can execute this narrow menu drill without a model.
- Movement continues to use the verified v0.22.1 controller. Main Menu, avatar change, world travel and unknown UI are not yet actuated by this module. No unattended public operation. No raw frames or chat sent to Muse.
- A valid simulation/model selection is not an actual VRChat action. Real validation requires the fresh private supervised session.


## K16 validation, 2026-12-28
Real local Muse, synthetic categorical replay (no game input). Initial prompt: OPEN matched, CLOSE chose OBSERVE (safe no-input). Clarified verified target role; two subsequent round trips matched 4/4, request times 1.916-6.438 s. Both temporary model processes released. Game window not present; live menu integration remains unverified.
