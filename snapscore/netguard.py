"""Refuse any outbound network connection that is not to this machine.

Installed at startup by the CLI. Even if a library tried to reach a remote
host (telemetry, a CDN, a cloud API...), the attempt fails and is recorded.
Loopback (127.0.0.0/8, ::1) and Unix sockets stay usable so that a local LLM
server can be reached.
"""
from __future__ import annotations

import ipaddress
import socket

attempts: list[tuple] = []  # (host, port, allowed)
_installed = False


class ExternalNetworkBlocked(OSError):
    pass


def _is_local(address) -> bool:
    if not isinstance(address, tuple):
        return True  # AF_UNIX path
    host = address[0]
    if host in ("localhost",):
        return True
    try:
        return ipaddress.ip_address(host.split("%")[0]).is_loopback
    except ValueError:
        return False  # a hostname that would need DNS


def _check(address):
    ok = _is_local(address)
    attempts.append((address[0] if isinstance(address, tuple) else str(address),
                     address[1] if isinstance(address, tuple) and len(address) > 1 else None, ok))
    if not ok:
        raise ExternalNetworkBlocked(f"外部への接続は禁止されています: {address[0]}")


def install():
    global _installed
    if _installed:
        return
    orig_connect, orig_connect_ex = socket.socket.connect, socket.socket.connect_ex
    orig_getaddrinfo = socket.getaddrinfo

    def connect(self, address):
        _check(address)
        return orig_connect(self, address)

    def connect_ex(self, address):
        _check(address)
        return orig_connect_ex(self, address)

    def getaddrinfo(host, *a, **kw):
        if host not in (None, "localhost") and not _is_local((host, 0)):
            attempts.append((host, None, False))
            raise ExternalNetworkBlocked(f"外部ホストの名前解決は禁止されています: {host}")
        return orig_getaddrinfo(host, *a, **kw)

    socket.socket.connect = connect
    socket.socket.connect_ex = connect_ex
    socket.getaddrinfo = getaddrinfo
    _installed = True
