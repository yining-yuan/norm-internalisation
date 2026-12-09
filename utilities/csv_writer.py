"""CSV persistence with schema preservation and atomic replacement."""
import csv
import os
from pathlib import Path
import tempfile


def safe_write_csv(path, fieldnames, rows, replace_key=None):
    """Append rows, preserving old columns and rows across schema changes.

    A replacement key can be a column name or a sequence of column names.
    Callers writing the same path concurrently must serialize their writes.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(fieldnames)
    existing = []
    if path.exists():
        with path.open(newline="") as handle:
            reader = csv.DictReader(handle)
            old_fields = reader.fieldnames or []
            if old_fields == fields and not replace_key:
                with path.open("a", newline="") as output:
                    csv.DictWriter(output, fieldnames=fields).writerows(rows)
                return
            existing = list(reader)
        fields = old_fields + [key for key in fields if key not in old_fields]
    if replace_key and rows:
        keys = (replace_key,) if isinstance(replace_key, str) else tuple(replace_key)
        drop = {tuple(str(row[key]) for key in keys) for row in rows}
        existing = [row for row in existing
                    if tuple(str(row.get(key)) for key in keys) not in drop]
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", newline="", dir=path.parent,
                                         prefix=f".{path.name}.", delete=False) as output:
            temporary = output.name
            writer = csv.DictWriter(output, fieldnames=fields)
            writer.writeheader()
            writer.writerows(existing)
            writer.writerows(rows)
        os.replace(temporary, path)
    finally:
        if temporary and os.path.exists(temporary):
            os.unlink(temporary)
