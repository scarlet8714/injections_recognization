"""Mock hospital HIS patient database (synthetic data only; separate from CYCH catalog).

Simulates two real-world pharmacy scenarios reported by hospital pharmacists:
  1. Patients whose return order is already recorded in HIS.
  2. Patients whose MRN exists in HIS (demographics / active ward info),
     but the return order itself was NOT pre-entered in HIS (paper-only return).
"""

from __future__ import annotations

import sqlite3
from contextlib import closing
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from src.core.paths import MOCK_PATIENTS_DB_PATH


@dataclass(frozen=True)
class HisReturnOrderItem:
    """One medication line recorded in the mock HIS return order table."""

    drug_serial: int
    code: str
    name: str
    chinese_name: str
    expected_qty: int
    unit: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class PatientRecord:
    """Synthetic patient demographics & HIS return-order registration status."""

    mrn: str
    name: str
    gender: str
    birth_date: str
    ward_bed: str
    attending_physician: str
    has_his_return_record: bool
    his_form_number: str | None = None
    his_return_items: list[HisReturnOrderItem] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "mrn": self.mrn,
            "name": self.name,
            "gender": self.gender,
            "birth_date": self.birth_date,
            "ward_bed": self.ward_bed,
            "attending_physician": self.attending_physician,
            "has_his_return_record": self.has_his_return_record,
            "his_form_number": self.his_form_number,
            "his_return_items": [item.to_dict() for item in self.his_return_items],
        }


# Synthetic demo patients (referencing real CYCH drug_serial primary keys).
SEED_PATIENTS = (
    # Matches the live reconstructed sample return form (MRN 00002345 王樣本)
    ("00002345", "王樣本", "男", "1991-04-18", "9B06-2", "周範例", 1, "0000012345"),
    # Patient with MRN in HIS, but return order NOT pre-entered in HIS (paper-only return)
    ("00006789", "林測試", "女", "1978-09-03", "7A12-1", "陳示範", 0, None),
    # Multi-injection return registered in HIS
    ("00004512", "張模擬", "男", "1965-11-22", "5C03-1", "李內科", 1, "0000012401"),
)

SEED_HIS_RETURN_ITEMS = (
    # MRN 00002345 (matches sample return form)
    ("00002345", 16472, "LASII", "Lasix 20mg 2mL inj", "來喜妥注射液", 2, "支"),
    ("00002345", 16384, "THROT", "Through 20mg tab", "便通樂膜衣錠", 1, "粒"),
    ("00002345", 17558, "GASTE", "Gaster 20mg tab", "非潰", 1, "粒"),
    # MRN 00004512 (pure injection batch)
    ("00004512", 15485, "CEFAZ", "Cefazolin 1000mg inj", "信華", 2, "支"),
    ("00004512", 16405, "TRANI", "Transamin 250mg 5mL inj", "斷血炎注射液", 1, "支"),
    ("00004512", 17294, "AMPI5", "Ampicillin 500mg inj", "安博黴素注射劑", 1, "支"),
)


def seed_mock_patients_db(db_path: Path = MOCK_PATIENTS_DB_PATH, *, overwrite: bool = False) -> Path:
    """Create and populate the synthetic mock patient HIS SQLite database."""
    db_path = Path(db_path)
    db_path.parent.mkdir(parents=True, exist_ok=True)
    if overwrite and db_path.exists():
        db_path.unlink()

    with closing(sqlite3.connect(db_path)) as db, db:
        db.executescript(
            """
            CREATE TABLE IF NOT EXISTS patients (
                mrn TEXT PRIMARY KEY,
                name TEXT NOT NULL,
                gender TEXT NOT NULL,
                birth_date TEXT NOT NULL,
                ward_bed TEXT NOT NULL,
                attending_physician TEXT NOT NULL,
                has_his_return_record INTEGER NOT NULL DEFAULT 0,
                his_form_number TEXT
            );
            CREATE TABLE IF NOT EXISTS his_return_items (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                mrn TEXT NOT NULL,
                drug_serial INTEGER NOT NULL,
                code TEXT NOT NULL,
                name TEXT NOT NULL,
                chinese_name TEXT NOT NULL,
                expected_qty INTEGER NOT NULL,
                unit TEXT NOT NULL,
                UNIQUE(mrn, drug_serial),
                FOREIGN KEY (mrn) REFERENCES patients(mrn)
            );
            """
        )
        db.executemany(
            """
            INSERT OR REPLACE INTO patients
            (mrn, name, gender, birth_date, ward_bed, attending_physician, has_his_return_record, his_form_number)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            SEED_PATIENTS,
        )
        db.executemany(
            """
            INSERT OR REPLACE INTO his_return_items
            (mrn, drug_serial, code, name, chinese_name, expected_qty, unit)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            SEED_HIS_RETURN_ITEMS,
        )
    return db_path


class MockPatientDatabase:
    """Read-only lookup helper over the synthetic mock patient HIS database."""

    def __init__(self, db_path: Path = MOCK_PATIENTS_DB_PATH):
        self.path = Path(db_path).resolve(strict=True)

    def lookup(self, mrn: str | None) -> PatientRecord | None:
        key = (mrn or "").strip()
        if not key:
            return None
        with closing(sqlite3.connect(self.path.as_uri() + "?mode=ro", uri=True)) as db:
            db.row_factory = sqlite3.Row
            db.execute("PRAGMA query_only=ON")
            row = db.execute("SELECT * FROM patients WHERE mrn = ?", (key,)).fetchone()
            if row is None:
                return None
            item_rows = db.execute(
                """
                SELECT drug_serial, code, name, chinese_name, expected_qty, unit
                FROM his_return_items
                WHERE mrn = ?
                ORDER BY id
                """,
                (key,),
            ).fetchall()
        items = [
            HisReturnOrderItem(
                drug_serial=int(r["drug_serial"]),
                code=str(r["code"]),
                name=str(r["name"]),
                chinese_name=str(r["chinese_name"]),
                expected_qty=int(r["expected_qty"]),
                unit=str(r["unit"]),
            )
            for r in item_rows
        ]
        return PatientRecord(
            mrn=str(row["mrn"]),
            name=str(row["name"]),
            gender=str(row["gender"]),
            birth_date=str(row["birth_date"]),
            ward_bed=str(row["ward_bed"]),
            attending_physician=str(row["attending_physician"]),
            has_his_return_record=bool(row["has_his_return_record"]),
            his_form_number=row["his_form_number"],
            his_return_items=items,
        )

    def list_patients(self) -> list[PatientRecord]:
        with closing(sqlite3.connect(self.path.as_uri() + "?mode=ro", uri=True)) as db:
            db.row_factory = sqlite3.Row
            db.execute("PRAGMA query_only=ON")
            mrns = [str(r["mrn"]) for r in db.execute("SELECT mrn FROM patients ORDER BY mrn")]
        return [rec for mrn in mrns if (rec := self.lookup(mrn)) is not None]


if __name__ == "__main__":
    path = seed_mock_patients_db(overwrite=True)
    db = MockPatientDatabase(path)
    print(f"Seeded mock HIS database: {path} ({len(db.list_patients())} patients)")
