"""The only code that touches the outside world. Written and owned by people."""

import hashlib
import html
import logging
import os
import sqlite3
from pathlib import Path

from pdc import Fixed, approved, comes_from, needs, secret, u64

_ROOT = Path("/srv/invoices")
_db = sqlite3.connect(":memory:")
_db.execute("CREATE TABLE IF NOT EXISTS invoice (id INTEGER, owner INTEGER, title TEXT, paid INTEGER)")
_db.execute("CREATE TABLE IF NOT EXISTS account (id INTEGER, salt BLOB, hash BLOB)")


@approved("Read rows. Values go in `values`, never in the text of the query.")
def query(sql: Fixed, values: tuple) -> list:
    return _db.execute(sql, values).fetchall()


@approved("The user that an invoice belongs to; 0 when there is no such invoice.")
def owner_of(invoice: u64) -> u64:
    row = _db.execute("SELECT owner FROM invoice WHERE id = ?", (invoice,)).fetchone()
    return row[0] if row else 0


@approved("Delete one invoice.")
@needs(lambda user, invoice: may_delete(user, owner_of(invoice)))
def delete_invoice(user: u64, invoice: u64) -> None:
    _db.execute("DELETE FROM invoice WHERE id = ?", (invoice,))


@approved("Make any text safe to show in a page.")
def escape(text: str) -> str:
    return html.escape(text)


@approved("Fill in a page. Only escaped text goes in.")
@needs(lambda title, rows: comes_from(title, escape) and comes_from(rows, escape))
def page(template: Fixed, title: str, rows: str) -> str:
    return template.replace("{title}", title).replace("{rows}", rows)


@approved("The stored password hash of a user; random when there is no such user.")
@secret("result")
def stored_hash(user: u64) -> bytes:
    row = _db.execute("SELECT hash FROM account WHERE id = ?", (user,)).fetchone()
    return row[0] if row else os.urandom(32)


@approved("Hash a password for comparison with stored_hash.")
@secret("password", "result")
def hash_password(user: u64, password: str) -> bytes:
    row = _db.execute("SELECT salt FROM account WHERE id = ?", (user,)).fetchone()
    return hashlib.scrypt(password.encode("utf-8", "replace"), salt=row[0] if row else b"-", n=2**14, r=8, p=1, dklen=32)


@approved("Write a line to the log, which many people can read.")
def log(line: str) -> None:
    logging.info("%s", line)
