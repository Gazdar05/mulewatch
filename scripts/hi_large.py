"""HI-Large: download, check, seal and build one day at a time (docs/hi_large_recipe.md). Labels from Sep 19 on are never loaded.

  python scripts/hi_large.py download   two files from Kaggle (17 GB), after the rules are committed and if the disk has room
  python scripts/hi_large.py load       CSV -> data/hi_large.duckdb, checked against Kaggle's description
  python scripts/hi_large.py build      Aug 8 - Sep 18, one day at a time -> data/hi_large/ (a stopped build continues)
  python scripts/hi_large.py blind      leak check: days rebuilt without any label or later transfer must have the same inputs
"""

import hashlib
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from mulewatch import db, sealed  # noqa: E402

RAW, OUT, DB = ROOT / "data" / "raw" / "hi_large", ROOT / "data" / "hi_large", ROOT / "data" / "hi_large.duckdb"
MANIFEST, RECIPE = ROOT / "docs" / "hi_large_manifest.json", "docs/hi_large_recipe.md"
DATASET = "ealtman2019/ibm-transactions-for-anti-money-laundering-aml"
# Kaggle's description, read 2026-12-23: exact bytes, and counts with the size of its own rounding.
BYTES = {"HI-Large_Trans.csv": 17_052_760_651, "HI-Large_Patterns.txt": 13_807_473}
DESCRIBED = {"transfers": (180_000_000, 500_000), "accounts": (2_116_000, 500), "laundering": (223_000, 500)}
HEADER = "Timestamp,From Bank,Account,To Bank,Account,Amount Received,Receiving Currency,Amount Paid,Payment Currency,Payment Format,Is Laundering"
WORK_GB, LEAVE_GB = 45, 40
BLIND_DAYS = ("2022-08-12", "2022-09-06")  # a Friday near the start and a Tuesday in the second check week


def off_description(counts: dict) -> list[str]:
    return [k for k, (want, rounding) in DESCRIBED.items() if abs(counts[k] - want) > rounding + 0.01 * want]


def may_download(free_gb: float, recipe_committed: bool) -> str:
    """'' or the reason not to."""
    if not recipe_committed:
        return "the rules are not committed"
    need = sum(BYTES.values()) / 1e9 + WORK_GB + LEAVE_GB
    return "" if free_gb >= need else f"not enough disk: {free_gb:.0f} GB free, {need:.0f} needed"


def git(*a) -> str:
    return subprocess.run(["git", *a], cwd=ROOT, capture_output=True, text=True).stdout.strip()


def download() -> int:
    committed = bool(git("ls-files", RECIPE)) and not git("status", "--porcelain", "--", RECIPE, "configs/release3.toml")
    why = may_download(shutil.disk_usage(ROOT).free / 1e9, committed)
    if why:
        sys.exit(f"STOP: {why}")
    RAW.mkdir(parents=True, exist_ok=True)
    kaggle = Path(sys.executable).with_name("kaggle.exe" if sys.platform == "win32" else "kaggle")
    for name in sorted(BYTES, key=BYTES.get):
        if not (RAW / name).exists():
            subprocess.run([str(kaggle), "datasets", "download", DATASET, "-f", name, "-p", str(RAW)], check=True)
            packed = RAW / f"{name}.zip"
            if packed.exists():
                shutil.unpack_archive(packed, RAW)
                if (RAW / name).stat().st_size == BYTES[name]:
                    packed.unlink()
    check_files()
    print("downloaded and the right size")
    return 0


def check_files() -> None:
    for name, size in BYTES.items():
        f = RAW / name
        if not f.exists():
            sys.exit(f"STOP: {name} is missing")
        if f.stat().st_size != size:
            sys.exit(f"STOP: {name} has {f.stat().st_size:,} bytes, expected {size:,}")
    with (RAW / "HI-Large_Trans.csv").open(encoding="utf-8") as f:
        if f.readline().strip() != HEADER:
            sys.exit("STOP: the columns differ from the other datasets")


def load() -> int:
    check_files()
    t, con = time.time(), db.connect(DB)
    sealed.tune(con, OUT / "spill", memory="5GB")
    counts = sealed.load(con, RAW / "HI-Large_Trans.csv", RAW / "HI-Large_Patterns.txt", sealed.HI_LARGE)
    counts["accounts"] = int(con.execute("SELECT count(*) FROM accounts").fetchone()[0])
    print("counts", counts, f"{time.time() - t:.0f}s", flush=True)
    per_day = con.execute("SELECT CAST(ts AS DATE)::VARCHAR AS day, count(*) AS n FROM transactions GROUP BY 1 ORDER BY 1").df()
    print(per_day.to_string(index=False))
    columns = [r[0] for r in con.execute("DESCRIBE transactions").fetchall() if r[0] != "is_laundering"]
    empty = con.execute("SELECT " + ", ".join(f"count(*) - count({c}) AS {c}" for c in columns) + " FROM transactions").df().iloc[0].astype(int).to_dict()
    const = sealed.learn_constants(con, sealed.HI_LARGE)
    # laundering per day is shown for development days only
    known = con.execute("SELECT CAST(ts AS DATE)::VARCHAR, sum(label)::INT FROM transaction_labels WHERE label IS NOT NULL GROUP BY 1 ORDER BY 1").fetchall()
    bad = off_description(counts) + ([f"empty values {empty}"] if any(empty.values()) else []) + ([] if const["hubs"] else ["hub rule"])
    MANIFEST.write_text(json.dumps({
        "source": f"Kaggle {DATASET}", "licence": "CDLA-Sharing-1.0", "loaded": time.strftime("%Y-%m-%d"), "recipe_commit": git("log", "-1", "--format=%h", "--", RECIPE),
        "files": {n: {"bytes": BYTES[n], "sha256": hashlib.file_digest((RAW / n).open("rb"), "sha256").hexdigest()} for n in BYTES},
        "counts": counts, "transfers_per_day": dict(zip(per_day["day"], per_day["n"].astype(int).tolist())), "empty_values": empty,
        "sealed_from": str(sealed.HI_LARGE.sealed_from.date()), "laundering_transfers_per_open_day": dict(known), "hubs_up_to_Sep_18": len(const["hubs"]),
        "usd_rates_from_Aug_1_to_7": const["rates"]}, indent=2) + "\n", encoding="utf-8", newline="\n")
    print("hubs", len(const["hubs"]), "| STOP: " + ", ".join(bad) if bad else "| matches the description")
    return int(bool(bad))


def build() -> int:
    con = db.connect(DB, read_only=True)
    sealed.tune(con, OUT / "spill", memory="5GB")
    sealed.check_sealed(con, sealed.HI_LARGE)
    for day in sealed.HI_LARGE.days("learn"):
        if not (OUT / f"truth_{day}.parquet").exists():  # written last, so the day is complete
            t = time.time()
            print(sealed.build_day(con, day, sealed.HI_LARGE, OUT), f"{time.time() - t:.0f}s", flush=True)
    return 0


def differences(a: Path, b: Path) -> list[str]:
    """The columns in which two files differ, in rows, values or empty places."""
    import numpy as np

    one, two = (db.connect(":memory:").execute(f"SELECT * FROM read_parquet('{f.as_posix()}')").df() for f in (a, b))
    if list(one.columns) != list(two.columns) or len(one) != len(two):
        return ["rows or column names"]
    same = lambda x, y: np.array_equal(x, y, equal_nan=x.dtype.kind == "f")
    return [c for c in one.columns if not same(one[c].to_numpy(), two[c].to_numpy())]


def blind() -> int:
    con, bad = db.connect(DB, read_only=True), []
    sealed.tune(con, OUT / "spill", memory="3GB")
    for day in BLIND_DAYS:
        t = time.time()
        copy = sealed.blind_copy(con, day, OUT / "blind")
        left = copy.execute("SELECT count(label) + count(typology), max(ts) FROM transaction_labels").fetchall()[0]
        sealed.build_day(copy, day, sealed.HI_LARGE, OUT / "blind")
        copy.close()
        found = [f"{w}: {c}" for w in ("rows", "edges") for c in differences(OUT / f"{w}_{day}.parquet", OUT / "blind" / f"{w}_{day}.parquet")]
        print(day, f"labels left {left[0]}, last transfer {left[1]}, different columns: {found or 'none'}, {time.time() - t:.0f}s", flush=True)
        bad += found + (["labels were left"] if left[0] else [])
    return int(bool(bad))


if __name__ == "__main__":
    todo = {"download": download, "load": load, "build": build, "blind": blind}
    if len(sys.argv) != 2 or sys.argv[1] not in todo:
        sys.exit(__doc__)
    sys.exit(todo[sys.argv[1]]())
