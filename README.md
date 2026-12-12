# What Is an Apartment in Almaty Worth? Predicting Asking Prices from krisha.kz Listings

**Amina Salamatolla** · Data Bootcamp (Section 001), NYU, Fall 2026 · Final Project

| Notebook | What is inside |
|---|---|
| [`notebooks/01_eda.ipynb`](notebooks/01_eda.ipynb) | data collection, parsing, cleaning, exploratory data analysis |
| [`notebooks/02_modeling.ipynb`](notebooks/02_modeling.ipynb) | models, tuning, test results, interpretation, robustness checks |
| [`presentation/`](presentation/almaty_apartment_prices_presentation.pdf) | 14-slide presentation built from the two notebooks (PDF to view on GitHub, PowerPoint with speaker notes) |

This README is the full write-up. Every number and figure below comes from the two notebooks.

---

## 1. Introduction

Almaty is the largest city in Kazakhstan and its housing market changes fast. New residential complexes are going up all over the city, while the center still has many Soviet-era brick and panel buildings. On **krisha.kz**, the main real-estate website in Kazakhstan, sellers choose their own asking price. So buyers and sellers both ask the same question: *is this price fair for this flat?*

**Predictive task.** Given what a listing says about a flat (size, rooms, floor, building type, year built, condition, district), predict its **asking price in tenge (₸)**. This is a regression problem. Because prices are right-skewed, the models predict **log(price)**, so errors are measured in percent.

**Data.** I collected **1,220 apartment-for-sale listings** in Almaty from krisha.kz myself on 10 December 2026. After cleaning, **984 resale listings** remain.

### CRISP-DM brief

| | |
|---|---|
| **Business objective** | Help buyers and sellers in Almaty judge whether an asking price is fair. A quick price estimate for any listing can flag over- or under-priced flats and help sellers choose a realistic price. |
| **Who would use it** | buyers, sellers, realtors, and the listing website itself (as an automatic "fair price" badge) |
| **What the data represent** | 1,220 apartment-for-sale listings in Almaty that I collected from krisha.kz on 10 Dec 2026: asking price, size, rooms, floor, district, year built, building type, condition and other details on each listing card |
| **What the data omit** | final **sale** prices; exact location (only the district); photos, view and full description; older listings; any change over time (one day only) |
| **Analytical direction** | regression on log(price): baseline → linear models → tree models, compared with cross-validation, with the best one tested once on held-out listings |
| **Success measure** | median absolute % error on the test set: clearly better than the baseline (≈ 34%), ideally under 15% |

**Summary of findings.**

- **Size matters most, then the district.** Price grows slightly faster than area (1% more area ≈ 1.14% higher price). For the same flat, **Bostandyk and Medeu are about 37% more expensive** than Alatau, and Turksib about 7% cheaper.
- **The building and its condition matter too.** Holding everything else fixed, a **new build (2023+) costs about 12% more** than one from 1991–2010, a flat in a **residential complex about 10% more**, and a flat that **needs renovation about 13% less** (a shell with no finish about 16% less) than a freshly renovated one. First and top floors are 6–7% cheaper.
- **My best model averages Ridge regression and gradient boosting.** It reaches a cross-validated **R² of 0.88** on log price and, on the test set, a **median error of 11.5%**: about ±5 M ₸ for a typical 45 M ₸ flat. 70% of test flats are predicted within ±20%.
- **With ~1,000 listings and no exact coordinates, simple models are as good as complex ones.** Linear regression, Ridge and gradient boosting tie, and random forest is the worst. The learning curve shows the error is **still falling**, so more data is the clearest way to improve.

## 2. Data Description

### How I collected the data

| | |
|---|---|
| Source | krisha.kz, "apartments for sale in Almaty", search results sorted by newest |
| Date | 10 December 2026 |
| Coverage | result pages 1–61, every listing card: **1,220 listings** |
| Method | krisha.kz shows scripts a "confirm you are not a robot" check, so I passed the check myself in a browser and saved the listing cards from the result pages in that session |
| Saved per listing | ID, title, price, address, short description, seller type, "urgent" tag |
| Not saved | names, phone numbers or any other personal data |

**Limitation:** these are **asking prices**, not the prices flats actually sold for, and they are a snapshot of one day.

### From text to variables

Everything on a listing card is text, so `src/data_prep.py` parses it with regular expressions (16 unit tests in `tests/` check the parsers and the cleaning):

| Variable | Parsed from | Example | Missing |
|---|---|---|---|
| `price_kzt` (**target**, as log) | price | "60 000 000 ₸" | 0% |
| `rooms`, `area_m2`, `floor`, `floors_total` | title | "2-комнатная квартира · 54 м² · 1/3 этаж" | floor 1.4%, total 2.5% |
| `district` | address | "Медеуский р-н, …" → Medeu | "not stated" 2.8% |
| `year_built` | description | "2015 г.п." | 0.2% |
| `building_type` | description | "монолитный дом" → monolith | "not stated" 3% |
| `condition` | description | "состояние: свежий ремонт" → fresh renovation | "not stated" 32% |
| `ceiling_m`, `bathroom`, `furniture` | description | "потолки 2.8м." | ceiling 9% |
| `in_complex`, `mortgaged` | description | "жил. комплекс …", "В залоге" | – |
| `seller_type`, `urgent_sale` | seller / tags | owner, realtor; "Срочно, торг" | – |

Derived features: `log_area`, `area_per_room`, `floor_ratio`, first/top-floor flags, and the building's era (Soviet ≤1990, 1991–2010, 2011–2022, new 2023+). When a seller left out the condition or building type, I kept "not stated" as its own category instead of dropping the listing.

### Cleaning

| Step | Rows removed | Rows left |
|---|---:|---:|
| Listings collected | | 1,220 |
| "From" prices: a developer's lowest price for a whole building, not the listed flat's price | 228 | 992 |
| Area outside 15–400 m² or more than 7 rooms | 8 | **984** |
| Price per m² outside 150k–4M ₸; exact duplicates | 0 | **984** |

**Is the data realistic?** My district medians are very close to a much larger public scrape of 39,000 krisha.kz listings from late November 2026 ([SultanMukashev/css5001-task6](https://github.com/SultanMukashev/css5001-task6)). For example, Medeu is 917k ₸/m² in my data vs 933k in theirs, and Turksib is 612k vs 611k. So my 984 listings represent the city's market well.

### Exploratory data analysis

**Price is right-skewed** (median 45 M ₸, mean 58.6 M ₸, max 520 M ₸). log(price) is close to symmetric, so all models predict log(price).

![Price distribution](reports/figures/01_price_distribution.png)

**Price grows a bit faster than area** (correlation 0.86 on the log-log scale, slope 1.14), but flats of the same size can differ in price by 2–3×.

![Area vs price](reports/figures/02_area_vs_price.png)

**District is the main location effect.** The southern districts near the mountains, Bostandyk (≈ 951k ₸/m²) and Medeu (≈ 917k), are about 50% more expensive per m² than Turksib in the north (≈ 612k). The boxes overlap a lot, though.

![Districts](reports/figures/03_district_boxplot.png)

**Year built (the variable from my project proposal) is not a straight line.** New buildings (2023+) have the highest price per m² (≈ 803k) and make up 42% of listings. But Soviet buildings (≈ 750k) are *not* the cheapest, because 60% of them are in the central districts. Buildings from 2011–2022 are the cheapest (≈ 705k), because they are often further out.

![Year built](reports/figures/04_year_built.png)

**Building, condition and floor:**
- Brick buildings cost the most per m², and panel the least.
- Freshly renovated flats cost the most per m² (≈ 833k).
- First and top floors are cheaper than middle floors.

These effects are tangled with location and age, which is why the models hold everything else fixed.

![Building, condition, floor](reports/figures/05_building_condition_floor.png)

![Correlations](reports/figures/06_correlations.png)

## 3. Models and Methods

**Set-up.** 21 features (9 numeric, 5 yes/no, 7 categorical). None of them is computed from the price, so there is no leakage. The data are split into **80% train (787) and 20% test (197)** with a fixed seed. Models are compared with **5-fold cross-validation on the training set**; the test set is used only once, at the end.

**Preprocessing** happens inside scikit-learn `Pipeline`s, so it is learned only from the training folds:
- **Linear models:** missing values filled with the median plus a "was missing" flag, standardized numbers, one-hot categories with one category dropped as the reference.
- **Tree models:** one-hot categories; missing numbers stay as NaN.

| Model | Why |
|---|---|
| Baseline | predicts the average log price; the bar every model must beat |
| Linear regression | interpretable: coefficients are % effects on price |
| Ridge (alpha by CV) | linear model with a penalty, for correlated features like area and rooms |
| Random forest | averages many trees; can learn curves and interactions |
| Gradient boosting (`HistGradientBoostingRegressor`) | small trees built one after another, each fixing the last one's errors |
| **Average of Ridge + tuned boosting** (`VotingRegressor`) | the two models make different mistakes, so averaging can cancel part of them |

**Tuning:** a grid search over 16 gradient-boosting settings (learning rate, tree size, leaf size, number of trees), with 5-fold CV on the training set.

**Metrics:** R² and RMSE on log(price). In tenge: mean absolute error, **median absolute % error**, and the **share of flats predicted within ±10%**.

**Extra checks:**
1. **GroupKFold by building:** every listing from the same complex or address stays in one fold, so the model is tested on buildings it has never seen.
2. **Learning curve:** does more data help?

## 4. Results and Interpretation

### Model comparison

| Model | CV R² (log) | CV RMSE (log) | Test R² | Test median % error | Test within ±10% |
|---|---:|---:|---:|---:|---:|
| Baseline (mean) | 0.00 | 0.574 | 0.00 | 34.1% | 15% |
| Linear regression | 0.863 | 0.211 | 0.800 | 13.4% | 41% |
| Ridge | 0.863 | 0.211 | 0.802 | 12.8% | 40% |
| Random forest | 0.836 | 0.231 | 0.787 | 14.9% | 33% |
| Gradient boosting | 0.863 | 0.211 | 0.800 | 11.7% | 43% |
| Gradient boosting (tuned) | 0.867 | 0.208 | 0.825 | 11.7% | 45% |
| **Average of Ridge + tuned boosting** | **0.877** | **0.200** | **0.827** | **11.5%** | **42%** |

![Model comparison](reports/figures/07_model_comparison.png)

- Every model beats the baseline by a wide margin: the error falls from ±57% to about ±21%.
- **Linear regression, Ridge and gradient boosting are tied, and random forest is the worst.** With large datasets, tree models usually win easily. Here there are fewer than 800 training rows and no exact coordinates, so the straight-line effects of size and district explain most of the price, and the trees have little extra structure to learn.
- Tuning boosting helped a little (all 16 settings scored 0.208–0.214; the best uses small trees with 7 leaves).
- **Averaging Ridge and boosting gives the lowest cross-validated error (0.200)**, so it is my final model. On the test set, its **median error is 11.5%** (≈ ±5 M ₸ for a typical 45 M ₸ flat), 42% of flats are within ±10% and 70% within ±20%.
- The test R² (0.83) is a bit lower than the CV R² (0.88). With only 197 test flats, one test set can be a little harder than average, so the cross-validated number is the more stable estimate.

![Predicted vs actual](reports/figures/08_pred_vs_actual.png)

### Where the model makes mistakes

![Errors by group](reports/figures/09_errors_by_group.png)

- **By district:** the error is lowest in Almaly and Turksib (≈ 8%) and highest in **Medeu (≈ 20%)**. Medeu mixes Soviet flats in the center with luxury new builds in the foothills, and the district label alone cannot tell them apart.
- **By price:** the error is about 10% for the cheaper half of flats and about **17% for the most expensive quarter**, whose prices depend on views and finishes.
- **The worst cases** are mostly new builds in Medeu with no condition given, listed far *below* the prediction (e.g. a 39.5 m² flat in a building due in 2027 for 23 M ₸ vs ~41 M ₸ predicted). These are probably offers in buildings that are not finished yet.

### What drives the price

**Ridge coefficients (% effect, everything else fixed):**

![Linear effects](reports/figures/10_linear_effects.png)

| Factor | Effect on price |
|---|---|
| District (vs Alatau) | Bostandyk **+37%**, Medeu **+37%**, Almaly +28%, Auezov +17%, Turksib −7% |
| Year built (vs 1991–2010) | new build 2023+ **+12%**, Soviet ≤1990 +9% |
| Condition (vs fresh renovation) | needs renovation **−13%**, shell / no finish **−16%**, older but tidy −7% |
| Building | in a residential complex **+10%**; monolith −12% and panel −4% vs brick |
| Floor (vs middle floors) | first floor **−7%**, top floor −6% |
| Ceiling height | about +7% per 0.2 m |
| Listing details | "urgent, negotiable" −1.5%, mortgaged −0.7%, owner vs agency −2% |

**Feature groups in the final model:** shuffling the **size** features increases the test RMSE by 0.38, **district** by 0.07, the **building** group by 0.05 and **condition** by 0.02. Floor position and listing details hardly matter once everything else is known.

![Group importance](reports/figures/11_group_importance.png)

**Shape of the effects (partial dependence, boosting):** the price rises steadily with area, from about 27 M ₸ at 30 m² to about 125 M ₸ at 150 m². The year-built line is almost flat until the 2010s and rises only for the newest buildings. So the U-shape in the EDA was mostly *location*: old buildings cost more because of where they are, not because they are old.

![Partial dependence](reports/figures/12_partial_dependence.png)

**Example:** the same 2-room, 60 m², renovated 2020 flat in a residential complex is predicted at **69 M ₸ in Bostandyk** and **64 M ₸ in Medeu**, but only **46 M ₸ in Alatau or Turksib**. Location alone changes the price by about 50%.

### Robustness checks

| Check | Ridge | Boosting (tuned) | **Average** |
|---|---:|---:|---:|
| Random 5-fold CV, RMSE (log) | 0.211 | 0.208 | **0.200** |
| **Unseen buildings** (GroupKFold), RMSE (log) | 0.212 | 0.208 | **0.200** |
| Unseen buildings, R² | 0.861 | 0.866 | **0.876** |

Both checks use only the training set, so the test set is used exactly once. On buildings it has never seen, the model is just as good. It learned general rules about size, district and the building, not the prices of particular buildings. The averaged model is still the best.

![Learning curve](reports/figures/13_learning_curve.png)

**Learning curve:** the error keeps falling as the training set grows (from 0.253 with 94 listings to 0.200 with 629). Ridge is already flattening out, while gradient boosting is still improving, so more listings would make the model better, and with several thousand listings the tree model would probably pull ahead.

## 5. Conclusion and Next Steps

**Conclusion.** The asking prices of Almaty apartments can be predicted fairly well from what a listing says. **Size** sets the scale of the price. The **district** moves it by up to about 37%. Whether the building is **new or in a residential complex** and whether the flat is **renovated** move it by another 10–16%. The floor and listing details matter little. My final model, an average of Ridge regression and tuned gradient boosting, predicts asking prices with a **median error of 11.5%**, explains about 83–88% of the variation in log prices, and works just as well on buildings it has never seen. A model like this could help buyers spot overpriced listings, help sellers choose a realistic price, or flag listings that are suspiciously cheap.

**Limitations.**
- **Asking prices, not sale prices.** Real deals are often a few percent lower after bargaining.
- **One day, ~1,000 listings.** The learning curve shows the model is still data-hungry. Listings sorted by "newest" also over-represent new builds and active sellers.
- **No exact location.** The district is a rough proxy; this causes the largest errors (in Medeu and for luxury flats).
- **Condition is missing for a third of listings**, and the short description leaves out the view, renovation quality and layout.

**Next steps.**
1. **Collect more listings** over several weeks: all result pages of all 8 districts, not just the newest 61 pages. The learning curve says this is the biggest win.
2. **Add exact location.** The map version of krisha.kz shows coordinates. Distance to the city center, the mountains and metro stations should cut the Medeu and luxury errors the most.
3. **Open each listing page** to get the full description, kitchen area and the number of photos, which would fill in the missing condition.
4. **Use the description text.** A multilingual text model (like the Hugging Face models from class) could read phrases such as "вид на горы" (mountain view) or "евроремонт" (premium renovation).
5. **Prediction intervals** (e.g. quantile gradient boosting), so the model can say "45–52 M ₸" instead of one number.

---

## Repository structure

```
├── README.md                  ← this write-up
├── data/
│   ├── raw/krisha_almaty_listings_2026-12-10.csv   the 1,220 listings I collected
│   └── processed/             created by 01_eda.ipynb (not tracked by git)
├── notebooks/
│   ├── 01_eda.ipynb           data collection, parsing, cleaning, EDA
│   └── 02_modeling.ipynb      modeling, results, interpretation
├── src/                       all code used by the notebooks
│   ├── data_prep.py           text parsers, cleaning, features
│   ├── modeling.py            pipelines, models, metrics, importance
│   └── plotting.py            one plot style for all figures
├── reports/figures/           every figure in this README
├── presentation/              slides built from the notebooks' figures (.pptx with speaker notes, .pdf)
├── tests/test_data_prep.py    16 unit tests (pytest)
└── requirements.txt
```

## How to run

```bash
pip install -r requirements.txt
pytest -q
jupyter nbconvert --to notebook --execute --inplace notebooks/01_eda.ipynb
jupyter nbconvert --to notebook --execute --inplace notebooks/02_modeling.ipynb
```

Or open the notebooks in VS Code / Jupyter and click *Run All*. Both run in about a minute on a laptop.
