"""Copy the G1 MID-360's IPv4 UDP point packets to the vision laptop."""

import socket
import struct


SENSOR = socket.inet_aton("192.168.123.120")
LAPTOP = ("192.168.123.222", 56301)


def point_payload(packet):
    if len(packet) < 28 or packet[0] >> 4 != 4 or packet[9] != 17:
        return None
    if packet[12:16] != SENSOR or struct.unpack_from("!H", packet, 6)[0] & 0x3FFF:
        return None
    offset = (packet[0] & 15) * 4
    if offset < 20 or offset + 8 > len(packet):
        return None
    source, dest, size = struct.unpack_from("!HHH", packet, offset)
    if 56301 in (source, dest) and 8 < size <= len(packet) - offset:
        return packet[offset + 8:offset + size]
    return None


def main():
    with socket.socket(socket.AF_PACKET, socket.SOCK_DGRAM, socket.htons(0x0800)) as capture:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sender:
            while True:
                packet, address = capture.recvfrom(65535)
                if address[2] == socket.PACKET_OUTGOING:
                    continue
                payload = point_payload(packet)
                if payload is not None:
                    sender.sendto(payload, LAPTOP)


if __name__ == "__main__":
    main()
