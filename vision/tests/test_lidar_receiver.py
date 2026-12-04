import socket
import struct
import time
import unittest

import numpy as np

from vision.lidar import HEADER, LidarPeople, LidarReceiver, PotentialPeople, pack_points, parse_packets, valid_packet


class PersonClusterTests(unittest.TestCase):
    def test_flat_fixture_without_vertical_span_is_not_person_like(self):
        points = np.array([[x, y, z] for x in (2.0, 2.05, 2.10) for y in (-0.05, 0, 0.05)
                           for z in (0.95, 1.0, 1.05)])
        clusters, _ = LidarPeople().clusters(points)
        self.assertEqual(len(clusters), 1)
        self.assertFalse(clusters[0]["person_like"])
        points[:, 2] = 0.95 + 4 * (points[:, 2] - 0.95)
        clusters, _ = LidarPeople().clusters(points)
        self.assertTrue(clusters[0]["person_like"])

    def test_potential_person_requires_repeat_hits_and_bridges_a_short_gap(self):
        tracker = PotentialPeople()
        candidate = {"x": -2.0, "y": 0.5}
        self.assertEqual(tracker.update([candidate], 1.0), [])
        self.assertEqual(tracker.update([], 1.1), [])
        self.assertEqual(tracker.update([candidate], 1.2), [])
        self.assertEqual(tracker.update([candidate], 1.3), [candidate])
        self.assertEqual(tracker.update([], 1.4), [candidate])
        self.assertEqual(tracker.update([], 1.7), [])


class PacketTests(unittest.TestCase):
    def test_final_burst_is_published_without_waiting_for_next_packet(self):
        receiver = LidarReceiver(port=0, bind="127.0.0.1", frame_s=.05)
        sender = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        try:
            sender.sendto(pack_points([[1, 0, 1]], 0, 0), receiver.sock.getsockname())
            # A short frame should be available before the former 0.2 s recv
            # timeout, even when this is the last datagram in the burst.
            deadline = time.monotonic() + .18
            while receiver.latest()[0] == 0 and time.monotonic() < deadline:
                time.sleep(.005)
            self.assertGreater(receiver.latest()[0], 0)
        finally:
            sender.close()
            receiver.close()

    def test_high_precision_packet_round_trip(self):
        pts = np.array([[1.234, -0.456, 0.789], [0, 0, 0]])
        decoded = parse_packets([pack_points(pts, 1, 1)])
        np.testing.assert_allclose(decoded, pts[:1], atol=0.001)

    def test_centimetre_format(self):
        payload = struct.pack("<hhhBB", 123, -45, 67, 100, 0)
        header = HEADER.pack(0, 44, 0, 1, 0, 0, 2, 0, bytes(12), 0, bytes(8))
        np.testing.assert_allclose(parse_packets([header + payload]), [[1.23, -0.45, 0.67]], atol=1e-6)

    def test_truncated_and_unsupported_packets_are_rejected(self):
        packet = pack_points([[1, 2, 3]], 0, 0)
        self.assertFalse(valid_packet(packet[:-1]))
        bad = bytearray(packet)
        bad[10] = 3
        self.assertFalse(valid_packet(bad))
        self.assertEqual(len(parse_packets([packet[:-1], bad, b"garbage"])), 0)

    def test_udp_disconnect_does_not_refresh_last_scan(self):
        receiver = LidarReceiver(port=0, bind="127.0.0.1", frame_s=0.05)
        sender = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        try:
            target = receiver.sock.getsockname()
            sender.sendto(pack_points([[1, 0, 1]], 0, 0), target)
            deadline = time.monotonic() + 2
            while receiver.latest()[0] == 0 and time.monotonic() < deadline:
                time.sleep(0.02)
            stamp, pts = receiver.latest()
            self.assertGreater(stamp, 0)
            self.assertEqual(len(pts), 1)
            time.sleep(0.65)
            self.assertEqual(receiver.latest()[0], stamp)
            self.assertIn("stale", receiver.error)
        finally:
            sender.close()
            receiver.close()


if __name__ == "__main__":
    unittest.main()
