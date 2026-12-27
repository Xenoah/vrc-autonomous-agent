using UdonSharp;
using UnityEngine;
using VRC.SDKBase;
using TMPro;

// Local-only readout for an owner-controlled calibration world. No networking,
// remote user data, interaction automation, or teleportation.
[UdonBehaviourSyncMode(BehaviourSyncMode.None)]
public class AgentTelemetryPanel : UdonSharpBehaviour
{
    public TextMeshPro output;
    public bool enabledByOwner = false;
    public bool writeDebugLog = false;
    private float nextSample;
    private int sequence;
    public override void Interact() { enabledByOwner = !enabledByOwner; if (!enabledByOwner && output != null) output.text = "Telemetry OFF"; }
    private void Update()
    {
        if (!enabledByOwner || Time.time < nextSample) return;
        nextSample = Time.time + 0.1f;
        VRCPlayerApi p = Networking.LocalPlayer;
        if (!Utilities.IsValid(p)) return;
        Vector3 xyz = p.GetPosition();
        Vector3 vel = p.GetVelocity();
        float yaw = p.GetTrackingData(VRCPlayerApi.TrackingDataType.Head).rotation.eulerAngles.y;
        string line = "VRCAGENT_TELEM " + (++sequence) + "|" + xyz.x.ToString("F3") + "|" + xyz.y.ToString("F3") + "|" + xyz.z.ToString("F3") + "|" + yaw.ToString("F2") + "|" + vel.x.ToString("F3") + "|" + vel.y.ToString("F3") + "|" + vel.z.ToString("F3");
        if (output != null) output.text = line;
        if (writeDebugLog) Debug.Log(line);
    }
}
