"""The request behind Heartbleed: type (1 byte), payload length (2 bytes), payload, padding.

The sender chooses the length field, so it can claim more payload than it sent.
"""

from pdc import case, cost, requirement

REQUEST = 1
RESPONSE = 2


@requirement("HB-1", "Stay silent exactly when the request is too short, has another type, or claims more than it sent.",
             lambda result, request: (len(result) == 0) == (
                 len(request) < 3 or request[0] != REQUEST
                 or 3 + (request[1] << 8 | request[2]) > len(request)))
@requirement("HB-2", "Otherwise answer with type 2, the same length field, and exactly that many bytes.",
             lambda result, request: len(result) == 0 or (
                 len(result) == 3 + (request[1] << 8 | request[2])
                 and result[0] == RESPONSE and result[1] == request[1] and result[2] == request[2]))
@requirement("HB-3", "The payload is the sender's own payload, byte for byte.",
             lambda result, request: len(result) == 0 or all(result[i] == request[i] for i in range(3, len(result))))
@cost(lambda request: 3 * len(request))
@case(b"\x01\x00\x02hi", result=b"\x02\x00\x02hi")
@case(b"\x01\x00\x02hi-padding", result=b"\x02\x00\x02hi")
@case(b"\x01\x40\x00hi", result=b"")
def respond(request: bytes) -> bytes: ...
