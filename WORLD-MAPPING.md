# Metric and public-operation roadmap

- Own/authorized world: bake collision and walkable grid from Unity mesh colliders/NavMesh; use Udon Player API position/velocity and head yaw for ground truth. No client mesh extraction or process memory reads.
- Other worlds: sparse image keyframes (160 ORB descriptors; ~6 KiB per keyframe), topology edges, relative visual pose, conservative relocalization. Unscaled matches are not absolute positions or safe paths. No dense mesh by default.
- Pair the master explicitly in a private lesson world. Use measured local position and authorized master position only, same instance, fresh frames, 1.8 m desired separation; unknown, stale, floor/collision/neutral failure -> STOP. No stalking or unconsented identity/voice recording.
- In public instances: no automatic public speech, invitations or interaction with strangers, no uncontrolled movement or disruption. Validate on private solo first and expand controlled owner-supervised tests before public use.
- Official manuals: https://docs.vrchat.com/docs/osc-as-input-controller, https://creators.vrchat.com/worlds/udon/players/player-positions/, https://docs.vrchat.com/docs/action-menu
- AgentTelemetryPanel source requires Unity/UdonSharp compile and VRChat Build & Test in an owned test world; not compiled or deployed here. The readout is opt-in, local player only. Debug logging stays off by default.

Public unattended autonomous client use needs separate authoritative confirmation under VRChat Terms section 13.2; official OSC support is not blanket permission for unattended public bots. Private supervised tests only. A world-native Udon NavMesh NPC is a separate authorized-world option.
