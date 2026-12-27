# Landmark ID autonomy
New, software-selected exploration (not replay): a bounded teacher-cleared private practice
square, 0.2 s OSC pulses, direction/neutral verification, least-tried actions. ORB descriptors
get local unique IDs; repeated feature matches reuse IDs when geometrically consistent.
Place UUIDs identify distinct visual patterns and are stored in a local NPZ for the current
connection. Strong neighbouring ambiguous views produce a region ID rather than a false exact
position; only within the confirmed visual envelope may the controller continue short motion.
Completely missing identity disables translation and triggers repeated capture/relocalization.
No claim of absolute metric pose, unseen floor safety, public autonomous operation, or
recovery after a different instance/connection. Start-Identity-Explorer.cmd permits fresh
or resumed supervised practice; Stop-Autonomous-Practice.cmd stops it. Read-only LAN monitor
displays place IDs, anonymous topology, feature counts and status, never raw frames/descriptors.

## v0.21: feedback and local recovery

- The verified movement command grid is dead reckoning in **pulse counts, not metres**.
  A predicted offset and known outgoing edges prioritize the landmark search; all candidates
  are still checked and ambiguous geometry is never resolved by command history alone.
- If capture is temporarily missing, the controller holds input neutral and retries up to
  12 grouped observations (bounded by the deadline). Only a stable visual match inside the
  original teacher-cleared envelope permits continuation. Persistent blank/unknown view
  stops in REVIEW. No unverified translation, no blind yaw, no cross-instance assumption.
- A movement mismatch with reliable stopped tracking and near-zero geometric displacement
  is an **obstacle candidate**, not proof of a wall. Avoid that direction within the region;
  unverified feedback otherwise stops for review. No offset is advanced for a blocked pulse.
- Atomic NPZ checkpoints preserve scope, node, command offset, attempted and blocked
  directions; a pending interrupted command requires a teacher re-anchor rather than
  reset to the centre. Legacy maps can be resumed only with fresh teacher clearance.
- Deadline and no-available-direction return PARTIAL, not COMPLETE.
- Dashboard reports command-grid offset, predicted offset, recovery count and obstacle
  candidates. These relative numbers are not metric localization.
- Offline tests include injected lost frames during execution, persistent blank frames,
  mismatch and alternate direction, timeout, contradictory prior and noncenter resume.
  Real in-game complete visual loss and recovery remain unverified.

For a recovered endpoint after lost observations, a known landmark outside the
predicted source/known outgoing transition set is relocalization only, not verified
movement. The prior pose and pending command remain checkpointed; no new input,
edge, or offset is committed until a teacher re-anchors. This includes a known
but unexpected destination after a possible warp. A same-region or known expected
endpoint is still not proof against a warp to identical imagery.
