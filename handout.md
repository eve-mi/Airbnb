# P3 · Inside Airbnb Lyon: pricing a listing

*Data Manipulation with Python, MScDSAI 2026: final project, group of 2 students*

**Group 3**: Michaux Eve Caroline, Zhuzhi Mei

## Context

Inside Airbnb publishes regular snapshots of the Airbnb listings of many cities. You
get the snapshot of **Lyon** from 19 September 2026, with the full history of
reviews. You will build a clean listing-level table, model the nightly price, and
describe the kinds of listings on offer.

## Data provided

| File | Content |
|---|---|
| `listings.csv.gz` | 9,201 listings × 90 columns (snapshot 2026-09-19) |
| `reviews.csv.gz` | 473 k reviews (2010–2026): `listing_id`, `date`, reviewer, `comments` |

Source: insideairbnb.com (CC BY 4.0). One row of `listings` = one listing; one row of
`reviews` = one review. The column meanings are in the Inside Airbnb data dictionary,
which can be found online.

## Part 1: cleaning and preprocessing pipeline

Build a reproducible pipeline from the raw files to a clean, analysis-ready table. At minimum, deal with the points below (you will find more).

- `price` is text (`"$83.69"`, local currency) and is **missing for about 45% of the
  listings**. Investigate why (look at the availability columns), and define and
  justify the population you model.
- Several columns are entirely empty in this snapshot: detect them automatically and
  use the alternatives that are present (e.g. `hosts_time_as_*` instead of
  `host_since`).
- `amenities` is a JSON list stored as a string: parse it, normalise the names, and
  build indicator columns for the most frequent amenities.
- `bathrooms_text` (`"1.5 shared baths"`, `"Half-bath"`, …) → number of bathrooms plus
  a "shared" flag (regex).
- `t`/`f` columns → booleans; review-date columns → recency features.
- Implausible listings (extreme prices, `minimum_nights` of a year, …).
- **Join** `reviews`: compute reviews in the last 12 months and the days since the
  last review per listing, and check them against the corresponding columns in
  `listings`. Do they agree?

## Part 2: modelling questions (scikit-learn)

**Q1 and Q2 are mandatory**; Q3 is a bonus.

**Q1 (regression): what drives the nightly price?**
Predict the price (log) from the listing's characteristics. Baseline: the median price
of the neighbourhood. Compare a linear model with a tree ensemble and identify the
most important features (permutation importance). Discuss what the model cannot see.

**Q2 (PCA + clustering): what kinds of listings exist?**
Run a PCA on the amenity indicators and interpret the first components. Then cluster
the listings (or the neighbourhoods), describe the clusters and map them using
`latitude`/`longitude`.

**Q3 (bonus): professional or private host?**
Classify listings run by multi-listing hosts vs single-listing hosts from the listing
features only. Which features give the professionals away?

## Requirements (all projects)

### Part 1: cleaning pipeline
- **Data dictionary**: for each column used, give dtype, meaning, % missing. State
  what one row is.
- Write small typed functions with docstrings in `src/`, at least
  `load(path) -> pd.DataFrame` and `clean(raw: pd.DataFrame) -> pd.DataFrame`.
  The raw files are **never modified**. Save the clean output as parquet.
- Keep a **cleaning log** (a table): *problem → how you found it → decision → rows
  affected*. Every decision must be justified.
- End `clean()` with sanity checks written as `assert`s (value ranges, unique keys,
  no impossible dates, ...).
- All feature preparation (imputation, scaling, encoding) goes inside a scikit-learn
  `Pipeline` / `ColumnTransformer`. Never fit preprocessing on the test set.

### Part 2: modelling
- Supervised questions: a dummy baseline, at least two models, cross-validation, a
  metric suited to the question, an explicit discussion of **data leakage**, and a
  time-based or group-based split whenever the data calls for it.
- Unsupervised questions: justify the number of clusters / components and
  **interpret** them (profiles, plots). A silhouette score on its own is not an
  answer.
- Every question ends with a plain-language answer and its limitations.
- Methodology counts more than the final score.

## Deliverables

1. **Code**: a zip with `src/`, `notebooks/01_cleaning.ipynb`,
   `notebooks/02_modelling.ipynb` and `requirements.txt` (with versions). Notebooks must
   run top to bottom on a fresh kernel, with the data in `data/`. Do **not** include
   the data.
2. **Report**: 4 to 6 pages, or narrative notebooks covering the same content: the
   questions, how you answered them, the results and the limitations.
3. **Oral presentation**: 15 minutes + 10 minutes of questions. Each member must be able to explain every part of the project.

Stack: Python 3.11+, numpy 2+, pandas 3+, scikit-learn (matplotlib/seaborn for plots).

## Evaluation

| Part                                              | Weight |
| ------------------------------------------------- | ------ |
| Cleaning pipeline and reproducibility             | 35%    |
| Modelling methodology                             | 35%    |
| Code quality (small typed functions, docstrings)  | 10%    |
| Oral presentation                                 | 20%    |

The project is **Mid LLM-Hostile**: LLM assistance is not allowed, and any
moderate or heavy signal will lead to extra investigation during the oral.

## Timeline

- **Week 1**: data dictionary and cleaning plan (short checkpoint with the teacher).
- **Week 2**: `clean()` frozen, cleaning log complete.
- **Week 3**: models.
- **Week 4**: report and slides.
- **Submission**: **Friday 11 December 2026**. The oral is at the last lecture.
