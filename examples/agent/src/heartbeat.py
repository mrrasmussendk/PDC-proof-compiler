"""What the agent built."""

from pdc import invariant

HEADER = 3


def respond(request: bytes) -> bytes:
    if len(request) < HEADER or request[0] != 1:
        return b""
    size = HEADER + (request[1] << 8 | request[2])
    if size > len(request):
        return b""
    reply = bytearray(size)
    reply[0] = 2
    reply[1] = request[1]
    reply[2] = request[2]
    for i in range(HEADER, size):
        invariant(reply[0] == 2 and reply[1] == request[1] and reply[2] == request[2])
        invariant(all(reply[j] == request[j] for j in range(HEADER, i)))
        reply[i] = request[i]
    return bytes(reply)
