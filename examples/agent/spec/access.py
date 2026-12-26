"""What we require. Written and owned by people; the agent may read it, not change it."""

from pdc import case, requirement, secret, u8, u64

ADMIN = 0b1000_0000


@requirement("ACCESS-1", "Never grant a right that the role does not have.",
             lambda result, role: result & ~role == 0)
@requirement("ACCESS-2", "Grant every ordinary right that is requested and that the role has, and no others.",
             lambda result, role, requested: result & ~ADMIN == role & requested & ~ADMIN)
@requirement("ACCESS-3", "Grant ADMIN only when the role has it, it is requested, and it was confirmed.",
             lambda result, role, requested, confirmed:
             (result & ADMIN != 0) == (role & requested & ADMIN != 0 and confirmed))
@case(0b1000_0011, 0b1000_0001, False, result=0b0000_0001)
@case(0b1000_0011, 0b1000_0001, True, result=0b1000_0001)
def grant(role: u8, requested: u8, confirmed: bool) -> u8: ...


@requirement("TAG-1", "Accept a message tag only if all 64 bits match.",
             lambda result, expected, given: result == (expected == given))
@secret("expected", reveals="whether the tag that was given is right")
@case(7, 7, result=True)
@case(7, 5, result=False)
def tag_matches(expected: u64, given: u64) -> bool: ...
