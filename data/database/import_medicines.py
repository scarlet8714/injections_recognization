import argparse
import json
import sqlite3
import string
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from pathlib import Path
from urllib.parse import urlencode


API_URL = "https://weba.cych.org.tw/PharmApi/pharm/search/misAPPQUERY"
SEARCH_TERMS = string.ascii_lowercase + string.ascii_uppercase + string.digits
TEXT_COLUMNS = (
    "drug_serial1",
    "drug_serial2",
    "drug_serial3",
    "drug_trade",
    "drug_cht",
    "drug_content",
    "drug_use",
    "drug_pic",
    "drug_pic_1",
    "drug_pic_2",
    "drug_pic2",
    "drug_pic2_1",
    "drug_pic2_2",
)
COLUMNS = ("drug_serial", *TEXT_COLUMNS)


def fetch_drugs(search_term):
    url = f"{API_URL}?{urlencode({'searchText': search_term})}"
    for attempt in range(4):
        result = subprocess.run(
            [
                "curl",
                "--fail",
                "--silent",
                "--show-error",
                "--connect-timeout",
                "15",
                "--max-time",
                "30",
                url,
            ],
            capture_output=True,
        )
        try:
            if result.returncode:
                raise OSError(result.stderr.decode(errors="replace").strip())
            records = json.loads(result.stdout)
            break
        except (OSError, ValueError) as error:
            if attempt == 3:
                raise
            print(f"Retrying searchText={search_term}: {error}", flush=True)
            time.sleep(2 ** attempt)

    if not isinstance(records, list):
        raise ValueError("Expected a JSON array of drugs")

    rows = []
    for record in records:
        if not isinstance(record, dict) or set(record) != set(COLUMNS):
            raise ValueError("Unexpected drug fields in the API response")
        if type(record["drug_serial"]) is not int:
            raise ValueError("Expected an integer drug_serial")
        rows.append(tuple(record[column] for column in COLUMNS))
    return rows


def save_drugs(database_path, rows):
    column_definitions = ", ".join(f"{column} TEXT" for column in TEXT_COLUMNS)
    columns = ", ".join(COLUMNS)
    placeholders = ", ".join("?" for _ in COLUMNS)
    with closing(sqlite3.connect(database_path)) as connection:
        with connection:
            connection.execute("BEGIN")
            connection.execute(
                f"CREATE TABLE IF NOT EXISTS drugs "
                f"(drug_serial INTEGER PRIMARY KEY, {column_definitions})"
            )
            inserted = connection.executemany(
                f"INSERT INTO drugs ({columns}) VALUES ({placeholders}) "
                "ON CONFLICT(drug_serial) DO NOTHING",
                rows,
            ).rowcount
            total = connection.execute("SELECT COUNT(*) FROM drugs").fetchone()[0]
    return inserted, total


def main():
    parser = argparse.ArgumentParser(description="Import CYCH drug results into SQLite.")
    parser.add_argument(
        "database",
        nargs="?",
        type=Path,
        default=Path(__file__).with_name("medicines.sqlite3"),
    )
    args = parser.parse_args()

    drugs_by_serial = {}
    differing_serials = set()
    source_count = 0
    with ThreadPoolExecutor(max_workers=3) as executor:
        downloads = [executor.submit(fetch_drugs, term) for term in SEARCH_TERMS]
        for index, (term, download) in enumerate(zip(SEARCH_TERMS, downloads), start=1):
            try:
                rows = download.result()
            except (OSError, ValueError) as error:
                parser.exit(1, f"searchText={term} failed: {error}\n")
            for row in rows:
                previous_row = drugs_by_serial.setdefault(row[0], row)
                if previous_row != row:
                    differing_serials.add(row[0])
            source_count += len(rows)
            print(f"[{index:02}/{len(SEARCH_TERMS)}] searchText={term}: {len(rows)} rows", flush=True)

    inserted, total = save_drugs(args.database, drugs_by_serial.values())
    print(f"Database: {args.database.resolve()}")
    print(f"Rows returned: {source_count}")
    print(f"Duplicate API rows skipped: {source_count - len(drugs_by_serial)}")
    if differing_serials:
        print(f"Serials with differing API data (kept first): {len(differing_serials)}")
    print(f"Rows inserted: {inserted}")
    print(f"Rows already in database: {len(drugs_by_serial) - inserted}")
    print(f"Total rows in database: {total}")


if __name__ == "__main__":
    main()
