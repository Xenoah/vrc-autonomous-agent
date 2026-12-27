# Stereo perception feasibility (experimental)

## Hardware and software status

K16 currently has VRChat installed, but SteamVR was not present in Steam's configured library at inspection. Steam's official store page for SteamVR (app 250820) is the prerequisite; no paid software is required. Installation was not started because Skydive reported that screen access could not be verified. No SteamVR settings or VRChat binaries were modified.

Official documented interfaces:
- https://github.com/ValveSoftware/openvr/blob/master/docs/Driver_API_Documentation.md
- https://github.com/ValveSoftware/openvr/blob/master/headers/openvr.h
- https://github.com/ValveSoftware/virtual_display
- https://docs.vrchat.com/docs/osc-as-input-controller

A separable VR runtime can support a virtual HMD/virtual display driver. An actual working no-headset SteamVR setup is not proven by the interface or sample alone. First validate the supported runtime and a test scene with the official driver API. Do not modify VRChat, bypass anti-cheat or spoof an unauthorized driver. The official compositor's per-eye mirror interfaces are the candidate for simultaneous capture. Distorted, blended, resampled or asynchronous views must not be treated as calibrated stereo.

## Processing

The Python entry point uses OpenCV native SGBM with left-right consistency, local texture checks, disparity validity and synchronization checks. Rectified per-eye calibration and physical-equivalent baseline must be measured/obtained from the runtime before metric output. On a synthetic rectified pair the depth formula is Z = focal_px * baseline_m / disparity_px. Blank or duplicated images and uncalibrated inputs are UNKNOWN, never a navigable free-space claim. Point clouds are in local camera coordinates, not a VRChat world pose. Nothing is sent to VRChat or the network.

The new processing module is independent; v0.21 remains the default desktop navigation. Do not enable stereo-driven motion until paired acquisition, rectification, test-scene metric error, coverage, frame age and load are measured, including through blank surfaces, occlusions, head rotation and dropouts. A low-resolution inference stream can run at reduced rate with the previous navigation fallback. No new control authority is granted by the presence of estimated depth.

Run offline regression with the repository's existing Python environment:
python -B -m unittest test_stereo_depth -v

No live HMD/VRChat stereo input has been tested yet.


K16 offline benchmark (synthetic textured plane, 320x240, disparity 12 px, 64 mm baseline): 1.600 m median, 63.75% valid pixels, 780 sampled points. 40 runs: median 17.30 ms, p95 19.22 ms, one OpenCV thread. Not end-to-end VR rendering or capture performance. 172 regression tests passed.
