# G1 MID-360 hardware preparation

The service receives raw Livox SDK2 Cartesian UDP packets relayed from PC2. It does not configure the MID-360 or command the robot. No external SDK or learned weights are needed for this receiver.

## Connection

1. Connect the laptop to the robot LAN using the robot-facing adapter. Existing project settings use laptop 192.168.123.222/24 and UDP 56301.
2. On PC2, use the existing relay for the laptop, or coordinate with the PC2 operator to install the supplied [relay script](tools/pc2_relay/g1-lidar-relay.py) and [systemd unit](tools/pc2_relay/g1-lidar-relay.service). The unit expects the script at `/usr/local/lib/g1-lidar-relay/relay.py` and forwards a copy of the point packets to the laptop. Confirm SLAM still receives scans before enabling automatic startup.
3. Ensure inbound UDP 56301 is allowed on the robot-facing interface. The launcher only checks settings; it does not change IP addresses or firewall rules.
4. Start the exp05 robot server providing `/api/status` with `arm.q` (15 upper-body angles) and optional `arm.imu_quat`. This receiver reads that endpoint and never publishes robot commands.

From PowerShell in `exp05/vision`:

```powershell
.\run_robot_vision.ps1 -LidarOnly
# Add the camera once packet reception and geometry have been verified:
.\run_robot_vision.ps1
# Override joint source or measured mount as required:
.\run_robot_vision.ps1 -LidarOnly -JointsUrl http://127.0.0.1:8100/api/status -LidarMount '0,0,0.45,180,0,0'
```

The default mount is the project's upside-down head mount: position [0,0,0.45] metres relative to torso_link, roll 180 degrees. Confirm this against the actual unit. Output frame is x forward, y left, z up with origin under the pelvis on the floor. Waist yaw and arms follow joint telemetry for the self-filter.

## Acceptance checks

- `/status`: packets and frames increase, invalid packet count stays low, `lidar.fresh` true and `joints.ok` true.
- `/people`: distance and bearing agree at measured front, left and right positions. Lidar-only people need movement before confirmation.
- `/top.jpg`: floor and the robot body are removed correctly; a person at the left appears left.
- `/people` proximity: a chair or person inside 1 metre blocks immediately, clearing takes 2 seconds beyond 1.2 metres. Static obstacles remain relevant.
- Stop the relay or disconnect the LiDAR stream: freshness must become false, proximity `state` becomes `unknown`, `valid` false and `motion_blocked` true. A stale `too_close` field alone is insufficient; consumers must honor validity and motion_blocked.
- Without fresh joint telemetry, proximity is also unknown because the self-filter pose is unverified. Do not test arm movement until joint/mount checks pass.

The receiver accepts millimetre and centimetre Cartesian formats; malformed/truncated packets and unsupported IMU/spherical formats are rejected. Structural validation is implemented; CRC validation, sender authentication and sensor-clock synchronization are not. Host receive time is used. Empty scans do not advance the valid scan timestamp.

The service reports advisory proximity; actual motion inhibition must be implemented by the robot behaviour/server owner. It does not replace the robot remote or a certified protective device. Hardware calibration and real packet capture are still required.

Protocol reference: [official Livox SDK2 definitions](https://github.com/Livox-SDK/Livox-SDK2/blob/master/include/livox_lidar_def.h).
