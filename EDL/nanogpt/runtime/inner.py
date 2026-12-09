#!/usr/bin/env python3
"""Inside the namespace: activate loopback, drop capabilities and execute the training command."""
import argparse
import ctypes
import fcntl
import socket
import struct
import subprocess


def loopback_up():
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as handle:
        value = fcntl.ioctl(handle.fileno(), 0x8913, struct.pack("16sH14x", b"lo", 0))
        name, flags = struct.unpack("16sH14x", value)
        fcntl.ioctl(handle.fileno(), 0x8914, struct.pack("16sH14x", name, flags | 1))


def drop_capabilities():
    # Direct capset(pid=0), not libcap's /proc/<namespace-pid> lookup against host procfs.
    class Header(ctypes.Structure):
        _fields_ = [("version", ctypes.c_uint32), ("pid", ctypes.c_int)]
    class Data(ctypes.Structure):
        _fields_ = [("effective", ctypes.c_uint32), ("permitted", ctypes.c_uint32), ("inheritable", ctypes.c_uint32)]
    libc = ctypes.CDLL(None, use_errno=True)
    for capability in range(64):
        libc.prctl(24, capability, 0, 0, 0)
    if libc.prctl(38, 1, 0, 0, 0) != 0 or libc.capset(ctypes.byref(Header(0x20080522, 0)), (Data * 2)()) != 0:
        raise RuntimeError("cannot drop sandbox capabilities")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("command", nargs=argparse.REMAINDER)
    args = p.parse_args()
    loopback_up()
    drop_capabilities()
    command = args.command[1:] if args.command[:1] == ["--"] else args.command
    return subprocess.call(command)


if __name__ == "__main__":
    raise SystemExit(main())
