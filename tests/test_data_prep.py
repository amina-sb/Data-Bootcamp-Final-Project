import numpy as np
import pandas as pd
import pytest

from src import data_prep as dp
from src import modeling as md

DESC = ("В залоге, жил. комплекс Sky Hills, монолитный дом, 2022 г.п., состояние: свежий ремонт, "
        "потолки 3м., санузел совмещенный, телефон: нет, интернет проводной, меблирована полностью, "
        "🔥 ПРОДАМ КВАРТИРУ")


# ---------- title and price ----------

def test_parse_title_full():
    out = dp.parse_title("2-комнатная квартира · 54 м² · 1/3 этаж")
    assert out == {"rooms": 2.0, "area_m2": 54.0, "floor": 1.0, "floors_total": 3.0}


def test_parse_title_without_floor():
    out = dp.parse_title("1-комнатная квартира · 26.91 м²")
    assert out["area_m2"] == pytest.approx(26.91)
    assert np.isnan(out["floor"]) and np.isnan(out["floors_total"])


def test_parse_title_floor_without_total():
    out = dp.parse_title("2-комнатная квартира · 79 м² · 5 этаж")
    assert out["floor"] == 5 and np.isnan(out["floors_total"])


def test_parse_title_not_a_flat():
    assert np.isnan(dp.parse_title("Дом · 200 м²")["rooms"])


def test_parse_price():
    assert dp.parse_price("25 500 000 ₸") == 25_500_000
    assert dp.parse_price("от 65 705 000 ₸") == 65_705_000
    assert np.isnan(dp.parse_price("договорная"))


# ---------- address and description ----------

def test_parse_district():
    assert dp.parse_district("Медеуский р-н, мкр Коктобе") == "Medeu"
    assert dp.parse_district("Аубакирова 35/525") == "not stated"


def test_parse_description_fields():
    assert dp.parse_building_type(DESC) == "monolith"
    assert dp.parse_year(DESC) == 2022
    assert dp.parse_ceiling(DESC) == pytest.approx(3.0)
    assert dp.parse_condition(DESC) == "fresh renovation"
    assert dp.parse_bathroom(DESC) == "combined"
    assert dp.parse_furniture(DESC) == "full"
    assert dp.parse_complex(DESC) == "Sky Hills"


def test_parse_description_missing_fields():
    text = "Продаю квартиру, звоните"
    assert dp.parse_building_type(text) == "not stated"
    assert dp.parse_condition(text) == "not stated"
    assert dp.parse_bathroom(text) == "not stated"
    assert np.isnan(dp.parse_year(text)) and np.isnan(dp.parse_ceiling(text))
    assert dp.parse_complex(text) is None


def test_condition_variants():
    assert dp.parse_condition("состояние: не новый, но аккуратный ремонт") == "older but tidy"
    assert dp.parse_condition("состояние: требует ремонта") == "needs renovation"
    assert dp.parse_condition("состояние: черновая отделка") == "shell (no finish)"


def test_bathroom_two_or_more_and_separate():
    assert dp.parse_bathroom("санузел 2 с/у и более, интернет") == "2 or more"
    assert dp.parse_bathroom("санузел раздельный") == "separate"


def test_storeys_and_impossible_values():
    assert dp.parse_storeys("жил. комплекс X, 9 этажей, 2026 г.п.") == 9
    assert dp.parse_storeys("3 этажа") == 3
    assert np.isnan(dp.parse_ceiling("потолки 27м."))     # typo, not a real ceiling
    assert np.isnan(dp.parse_year("1700 г.п."))


# ---------- full pipeline on a tiny fake raw file ----------

def _raw():
    row = dict(id=1, page=1, title="2-комнатная квартира · 60 м² · 3/9 этаж", price="60 000 000 ₸",
               address="Бостандыкский р-н, Тимирязева 1", description=DESC, seller="user-owner",
               owner_label="", labels=np.nan, date="10 дек.")
    rows = [dict(row, id=i, address=f"Бостандыкский р-н, Тимирязева {i}") for i in range(4)]
    rows.append(dict(row, id=10, address="Бостандыкский р-н, Тимирязева 0"))        # exact duplicate of id 0
    rows.append(dict(row, id=11, price="от 40 000 000 ₸", seller="user-complex"))     # developer "from" price
    rows.append(dict(row, id=12, title="9-комнатная квартира · 600 м² · 2/3 этаж"))   # too big
    rows.append(dict(row, id=13, title="1-комнатная квартира · 35 м²",
                     description="жил. комплекс Y, 12 этажей, 2027 г.п.", labels="Срочно, торг"))
    return pd.DataFrame(rows)


def test_pipeline_cleans_and_logs():
    clean, log = dp.clean_listings(dp.parse_listings(_raw()))
    assert set(clean["id"]) == {0, 1, 2, 3, 13}
    assert log["rows_left"].iloc[0] == 8 and log["rows_left"].iloc[-1] == 5
    assert log["rows_removed"].sum() == 3


def test_pipeline_features():
    feats = dp.add_features(dp.clean_listings(dp.parse_listings(_raw()))[0])
    first = feats[feats["id"] == 0].iloc[0]
    assert first["district"] == "Bostandyk" and first["seller_type"] == "owner"
    assert first["mortgaged"] == 1 and first["in_complex"] == 1
    assert first["era"] == "2011–2022" and first["is_first_floor"] == 0
    new = feats[feats["id"] == 13].iloc[0]
    assert new["floors_total"] == 12            # taken from "12 этажей" in the description
    assert np.isnan(new["is_top_floor"])        # floor unknown -> floor flags unknown
    assert new["urgent_sale"] == 1 and new["era"] == "new (2023+)"
    assert feats["log_price"].notna().all()


# ---------- modeling helpers ----------

def test_regression_report_perfect_prediction():
    y = np.log(np.array([10e6, 20e6, 40e6]))
    rep = md.regression_report(y, y)
    assert rep["R2 (log price)"] == pytest.approx(1)
    assert rep["MAE (mln ₸)"] == pytest.approx(0)
    assert rep["Share within ±10%"] == 100


def test_no_price_columns_in_features():
    for col in md.ALL_FEATURES:
        assert "price" not in col


def test_building_groups_uses_complex_then_address():
    df = pd.DataFrame({"complex_name": ["Sky Hills", "Sky Hills", None],
                       "address": ["A 1", "A 2", "Б 3"]})
    g = md.building_groups(df)
    assert g.iloc[0] == g.iloc[1] == "sky hills"
    assert g.iloc[2] == "б 3"
