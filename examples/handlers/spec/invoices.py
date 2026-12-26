"""What we require of the invoice pages."""

from pdc import case, handler, requirement, u64


@requirement("INV-1", "Only the owner may delete an invoice, and nobody owns a missing one.",
             lambda result, user, owner: result == (user == owner and owner != 0))
@case(7, 7, result=True)
@case(7, 8, result=False)
@case(0, 0, result=False)
def may_delete(user: u64, owner: u64) -> bool: ...


@handler("INV-2", "Delete an invoice for a signed-in user.")
def delete(user: u64, invoice: u64) -> str: ...


@handler("INV-3", "Show the user's invoices, sorted as asked.", returns="page")
def show(user: u64, search: str, sort: str) -> str: ...
