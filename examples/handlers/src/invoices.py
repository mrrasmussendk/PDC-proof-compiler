"""What the agent built."""

from gateway import delete_invoice, escape, owner_of, page, query
from pdc import u64

COLUMNS = {"title": "title", "newest": "id DESC"}
TEMPLATE = "<h1>{title}</h1><pre>{rows}</pre>"


def may_delete(user: u64, owner: u64) -> bool:
    return owner != 0 and user == owner


def delete(user: u64, invoice: u64) -> str:
    if not may_delete(user, owner_of(invoice)):
        return "not found"
    delete_invoice(user, invoice)
    return "deleted"


def show(user: u64, search: str, sort: str) -> str:
    order = COLUMNS.get(sort, "id")
    rows = query(f"SELECT title FROM invoice WHERE owner = ? AND title LIKE ? ORDER BY {order}", (user, _pattern(search)))
    return page(TEMPLATE, escape(f"Invoices matching {search}"), escape("\n".join([row[0] for row in rows])))


def _pattern(search: str) -> str:
    return "%" + search.replace("%", "") + "%"
