"""Loading, cleaning and feature engineering for my krisha.kz Almaty listings.

The raw file has one row per listing card as it appears on the krisha.kz search
results page (title, price, address, short description, seller type). Every number
is parsed out of that text here, so the notebooks only call functions and show results.
"""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "processed"
RAW_FILE = RAW_DIR / "krisha_almaty_listings_2026-12-10.csv"

COLLECTION_YEAR = 2026

DISTRICTS = {
    "Алатауский": "Alatau",
    "Алмалинский": "Almaly",
    "Ауэзовский": "Auezov",
    "Бостандыкский": "Bostandyk",
    "Жетысуский": "Zhetysu",
    "Медеуский": "Medeu",
    "Наурызбайский": "Nauryzbay",
    "Турксибский": "Turksib",
}

BUILDING_TYPES = {"монолитный": "monolith", "панельный": "panel", "кирпичный": "brick", "иной": "other"}

CONDITIONS = {
    "свежий ремонт": "fresh renovation",
    "не новый, но аккуратный ремонт": "older but tidy",
    "требует ремонта": "needs renovation",
    "черновая отделка": "shell (no finish)",
    "свободная планировка": "shell (no finish)",
}

BATHROOMS = {"совмещенный": "combined", "раздельный": "separate", "2 с/у и более": "2 or more"}
FURNITURE = {"меблирована полностью": "full", "меблирована частично": "partial", "без мебели": "none"}

SELLERS = {"user-owner": "owner", "user-specialist": "realtor",
           "user-company": "agency", "user-complex": "developer"}

# Cleaning limits: values outside these are almost always typing mistakes
AREA_RANGE = (15, 400)                       # m²
ROOMS_MAX = 7
PRICE_PER_M2_RANGE = (150_000, 4_000_000)    # tenge per m²
MAX_FLOORS = 50

# ---------------------------------------------------------------------------
# Text parsers (each one is unit-tested in tests/)
# ---------------------------------------------------------------------------
TITLE_RE = re.compile(
    r"(?P<rooms>\d+)-комнатная квартира\s*·\s*(?P<area>[\d.]+)\s*м²"
    r"(?:\s*·\s*(?P<floor>\d+)(?:/(?P<floors>\d+))?\s*этаж)?"
)
YEAR_RE = re.compile(r"(\d{4})\s*г\.п\.")
CEILING_RE = re.compile(r"потолки\s*([\d.]+)\s*м")
STOREYS_RE = re.compile(r"(\d+)\s*этаж(?:а|ей)?\b")
COMPLEX_RE = re.compile(r"жил\. комплекс ([^,]+)")
KITCHEN_RE = re.compile(r"кухня\s*([\d.]+)\s*м²")


def parse_title(title: str) -> dict:
    """'2-комнатная квартира · 54 м² · 1/3 этаж' -> rooms, area, floor, floors_total."""
    m = TITLE_RE.search(str(title))
    if not m:
        return {"rooms": np.nan, "area_m2": np.nan, "floor": np.nan, "floors_total": np.nan}
    num = lambda x: float(x) if x else np.nan
    return {"rooms": num(m["rooms"]), "area_m2": num(m["area"]),
            "floor": num(m["floor"]), "floors_total": num(m["floors"])}


def parse_price(text: str) -> float:
    """'25 500 000 ₸' -> 25500000.0; no digits -> NaN."""
    digits = re.sub(r"\D", "", str(text))
    return float(digits) if digits else np.nan


def parse_district(address: str) -> str:
    """'Медеуский р-н, мкр Коктобе ...' -> 'Medeu'. Listings without a district
    are mostly in suburbs or new areas on the city edge."""
    for ru, en in DISTRICTS.items():
        if str(address).startswith(ru):
            return en
    return "not stated"


def _first_match(text: str, mapping: dict, default="not stated") -> str:
    text = str(text).lower()
    for ru, en in mapping.items():
        if ru in text:
            return en
    return default


def parse_building_type(description: str) -> str:
    text = str(description).lower()
    for ru, en in BUILDING_TYPES.items():
        if f"{ru} дом" in text:
            return en
    return "not stated"


def parse_condition(description: str) -> str:
    return _first_match(description, CONDITIONS)


def parse_bathroom(description: str) -> str:
    m = re.search(r"санузел\s*([^,]+)", str(description))
    return _first_match(m.group(1) if m else "", BATHROOMS)


def parse_furniture(description: str) -> str:
    return _first_match(description, FURNITURE)


def parse_year(description: str) -> float:
    m = YEAR_RE.search(str(description))
    if not m:
        return np.nan
    year = float(m.group(1))
    return year if 1900 <= year <= COLLECTION_YEAR + 3 else np.nan


def parse_ceiling(description: str) -> float:
    m = CEILING_RE.search(str(description))
    if not m:
        return np.nan
    value = float(m.group(1).rstrip("."))
    return value if 2.2 <= value <= 5.0 else np.nan


def parse_storeys(description: str) -> float:
    """New-build cards say '9 этажей' instead of 'floor/total' in the title."""
    m = STOREYS_RE.search(str(description))
    return float(m.group(1)) if m else np.nan


def parse_complex(description: str):
    m = COMPLEX_RE.search(str(description))
    return m.group(1).strip() if m else None


# ---------------------------------------------------------------------------
# Raw -> clean -> features
# ---------------------------------------------------------------------------

def load_raw(path: Path | str = RAW_FILE) -> pd.DataFrame:
    return pd.read_csv(path)


def parse_listings(raw: pd.DataFrame) -> pd.DataFrame:
    """Turn the text columns of the raw file into one tidy table of numbers and categories."""
    desc = raw["description"].fillna("")
    out = pd.concat([raw[["id"]].reset_index(drop=True),
                     raw["title"].apply(parse_title).apply(pd.Series).reset_index(drop=True)], axis=1)
    out["floors_total"] = out["floors_total"].fillna(desc.apply(parse_storeys).reset_index(drop=True))
    out["price_kzt"] = raw["price"].apply(parse_price).values
    out["is_price_from"] = raw["price"].astype(str).str.strip().str.startswith("от").values
    out["address"] = raw["address"].values
    out["district"] = raw["address"].apply(parse_district).values
    out["building_type"] = desc.apply(parse_building_type).values
    out["year_built"] = desc.apply(parse_year).values
    out["ceiling_m"] = desc.apply(parse_ceiling).values
    out["condition"] = desc.apply(parse_condition).values
    out["bathroom"] = desc.apply(parse_bathroom).values
    out["furniture"] = desc.apply(parse_furniture).values
    out["complex_name"] = desc.apply(parse_complex).values
    out["mortgaged"] = desc.str.contains("В залоге").astype(int).values
    out["seller_type"] = raw["seller"].map(SELLERS).fillna("realtor").values
    out["urgent_sale"] = raw["labels"].fillna("").str.contains("Срочно").astype(int).values
    return out


def clean_listings(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Apply the cleaning steps in order and log how many rows each step removes."""
    df = df.copy()
    log = [("listings collected", len(df))]

    def step(name, mask):
        nonlocal df
        df = df[mask].copy()
        log.append((name, len(df)))

    step("parsed rooms, area and price", df[["rooms", "area_m2", "price_kzt"]].notna().all(axis=1))
    step("drop 'from' prices (developer's lowest price, not this flat's price)", ~df["is_price_from"])
    step(f"keep area {AREA_RANGE[0]}–{AREA_RANGE[1]} m² and 1–{ROOMS_MAX} rooms",
         df["area_m2"].between(*AREA_RANGE) & df["rooms"].between(1, ROOMS_MAX))
    ppm = df["price_kzt"] / df["area_m2"]
    step("keep price per m² 150k–4M ₸", ppm.between(*PRICE_PER_M2_RANGE))
    step("drop duplicates (same flat posted twice)",
         ~df.duplicated(["address", "area_m2", "floor", "rooms", "price_kzt"], keep="first"))

    df.loc[df["floors_total"] > MAX_FLOORS, "floors_total"] = np.nan
    df.loc[df["floor"] > df["floors_total"], "floor"] = np.nan

    log_df = pd.DataFrame(log, columns=["step", "rows_left"])
    log_df["rows_removed"] = (-log_df["rows_left"].diff()).fillna(0).astype(int)
    return df.reset_index(drop=True), log_df


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["price_mln"] = out["price_kzt"] / 1e6
    out["log_price"] = np.log(out["price_kzt"])
    out["price_per_m2"] = out["price_kzt"] / out["area_m2"]
    out["log_area"] = np.log(out["area_m2"])
    out["area_per_room"] = out["area_m2"] / out["rooms"]

    out["building_age"] = COLLECTION_YEAR - out["year_built"]
    out["era"] = pd.cut(out["year_built"], [0, 1990, 2010, 2022, 3000],
                        labels=["Soviet (≤1990)", "1991–2010", "2011–2022", "new (2023+)"]).astype(str)
    out.loc[out["year_built"].isna(), "era"] = "not stated"

    out["floor_ratio"] = out["floor"] / out["floors_total"]
    out["is_first_floor"] = (out["floor"] == 1).astype(float)
    out["is_top_floor"] = ((out["floor"] == out["floors_total"]) & (out["floors_total"] > 1)).astype(float)
    unknown = out["floor"].isna() | out["floors_total"].isna()
    out.loc[unknown, ["is_first_floor", "is_top_floor"]] = np.nan

    out["in_complex"] = out["complex_name"].notna().astype(int)
    return out


def load_clean_data(path: Path | str = RAW_FILE) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Shortcut used by both notebooks: raw text -> parsed -> clean -> features."""
    clean, log = clean_listings(parse_listings(load_raw(path)))
    return add_features(clean), log
