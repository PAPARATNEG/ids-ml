"""Обернуть пакеты Linux cooked и loopback из PCAP в Ethernet для CICFlowMeter."""

from __future__ import annotations

import argparse
from pathlib import Path
import struct


BYTE_ORDER = {b"\xd4\xc3\xb2\xa1": "<", b"\x4d\x3c\xb2\xa1": "<",
              b"\xa1\xb2\xc3\xd4": ">", b"\xa1\xb2\x3c\x4d": ">"}
LINK_HEADERS = {0: 4, 108: 4, 113: 16, 276: 20}
ETHERNET_BYTES = 14
LOOPBACK_TYPES = {2: b"\x08\x00", **dict.fromkeys((10, 23, 24, 28, 30), b"\x86\xdd")}


def ethernet_header(frame, link_type, order):
    if link_type == 113:
        return bytes(6) + frame[6:12] + frame[14:16]
    if link_type == 276:
        return bytes(6) + frame[12:18] + frame[:2]
    family, = struct.unpack_from((">" if link_type == 108 else order) + "I", frame)
    return bytes(12) + LOOPBACK_TYPES.get(family, b"\x00\x00")


def convert(source: Path, destination: Path) -> int:
    with source.open("rb") as incoming:
        header = incoming.read(24)
        if len(header) != 24 or header[:4] not in BYTE_ORDER:
            raise ValueError("Expected an original classic PCAP")
        order = BYTE_ORDER[header[:4]]
        snaplen, link_type = struct.unpack_from(order + "II", header, 16)
        prefix = LINK_HEADERS.get(link_type)
        if prefix is None or snaplen < prefix:
            raise ValueError("Expected a Linux cooked or loopback PCAP")
        offset = ETHERNET_BYTES - prefix
        record = struct.Struct(order + "IIII")
        count = 0
        staging = destination.with_suffix(destination.suffix + ".partial")
        outgoing = staging.open("xb")
        try:
            with outgoing:
                outgoing.write(header[:16] + struct.pack(order + "II", snaplen + offset, 1))
                while fields := incoming.read(record.size):
                    seconds, subseconds, captured, length = record.unpack(fields)
                    if not prefix <= captured <= min(length, snaplen, 16 * 1024 * 1024):
                        raise ValueError("Invalid PCAP frame length")
                    frame = incoming.read(captured)
                    if len(frame) != captured:
                        raise ValueError("Truncated PCAP frame")
                    outgoing.write(record.pack(seconds, subseconds, captured + offset, length + offset))
                    outgoing.write(ethernet_header(frame, link_type, order) + frame[prefix:])
                    count += 1
            staging.rename(destination)
        except (OSError, ValueError, struct.error):
            staging.unlink(missing_ok=True)
            raise
    return count


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args(argv)
    if args.destination.exists() or args.destination.with_suffix(args.destination.suffix + ".partial").exists():
        parser.error("Choose a new destination")
    print(f"Converted {convert(args.source, args.destination):,} frames")


if __name__ == "__main__":
    main()
