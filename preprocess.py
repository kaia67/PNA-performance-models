import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd


def build_windows(data_path=Path("data/DATA.csv"), doi_path=Path("data/DATA_doi.xlsx")):
    raw = pd.read_csv(data_path, encoding="utf-8-sig", dtype=str, keep_default_na=False)
    mapping = pd.read_excel(doi_path, dtype=str, keep_default_na=False)
    if not mapping.project_id.is_unique:
        raise ValueError
    doi = mapping.set_index("project_id").doi
    features = raw.columns[1:14].tolist()
    targets = ["E_NH3_N", "E_NO2_N", "E_NO3_N", "NRE"]
    if raw.columns[14:].tolist() != targets:
        raise ValueError
    if not np.isfinite(raw[targets].apply(pd.to_numeric).to_numpy()).all():
        raise ValueError
    if not doi.loc[raw.project_id.unique()].ne("").all():
        raise ValueError
    if not raw.project_id.ne("").all():
        raise ValueError
    rows = raw.assign(source_row=np.arange(1, len(raw) + 1), numeric_day=raw.Day.astype(int))
    static = ["R_types", "S_types", "Volume"]
    columns = ["project_id", "doi", "series_id", "window_size", "horizon_steps",
               "target_source_row", "target_day", "window_elapsed_days",
               *[f"source_row_t{i}" for i in range(1, 6)],
               *[f"day_gap_t{i}" for i in range(2, 6)],
               *[f"{feature}_t{i}" for i in range(1, 6) for feature in features], *targets]
    records = []
    for project, project_rows in rows.groupby("project_id", sort=False):
        changes = project_rows[static].ne(project_rows[static].shift()).any(axis=1)
        boundaries = project_rows.numeric_day.diff().lt(0) | changes
        number = 0
        for _, run in project_rows.groupby(boundaries.cumsum(), sort=False):
            eligible = run.loc[~run.numeric_day.duplicated(keep=False)]
            breaks = eligible.numeric_day.diff().gt(3) | eligible.source_row.diff().ne(1)
            for _, segment in eligible.groupby(breaks.cumsum(), sort=False):
                number += 1
                ids = segment.source_row.tolist()
                days = segment.numeric_day.tolist()
                values = segment[features].to_numpy()
                for end in range(4, len(segment)):
                    start = end - 4
                    gaps = [days[i] - days[i - 1] for i in range(start + 1, end + 1)]
                    records.append([
                        project, doi.loc[project], f"{project}_S{number:03d}", 5, 0,
                        ids[end], days[end], days[end] - days[start],
                        *ids[start:end + 1], *gaps, *values[start:end + 1].ravel(),
                        *segment.iloc[end][targets].tolist(),
                    ])
    result = pd.DataFrame(records, columns=columns)
    categorical = {"project_id", "doi", "series_id",
                   *[f"{name}_t{i}" for i in range(1, 6) for name in static[:2]]}
    for name in columns:
        if name not in categorical:
            result[name] = pd.to_numeric(result[name], errors="raise")
    return result


def process_references(input_path=Path("data/raw_reference.csv")):
    from nltk.corpus import stopwords
    from nltk.tokenize import word_tokenize
    from sklearn.feature_extraction.text import TfidfVectorizer

    frame = pd.read_csv(input_path)
    stop_words = set(stopwords.words("english"))
    corpus = []
    for text in frame.Abstract.tolist():
        text = re.sub(r"[^a-zA-Z\s]", "", text.lower())
        tokens = [word for word in word_tokenize(text) if word not in stop_words and len(word) > 2]
        corpus.append(" ".join(tokens))
    vectorizer = TfidfVectorizer(ngram_range=(2, 3), min_df=5)
    matrix = vectorizer.fit_transform(corpus)
    keywords = pd.DataFrame({"n_gram": vectorizer.get_feature_names_out(),
                             "tfidf": matrix.sum(axis=0).A1})
    keywords = keywords.sort_values("tfidf", ascending=False).head(100)
    filtered = frame.loc[(frame["Document Type"] == "Article") & (frame["Publication Year"] >= 2015)].copy()
    priority = {
        "high": ["partial nitritation", "nitrogen removal", "anammox bacteria", "pna"],
        "medium": ["nitrogen removal efficiency", "granular sludge", "hrt"],
        "low": ["wastewater treatment", "removal rate", "microbial community", "dissolved oxygen"],
    }
    vocabulary = [term for terms in priority.values() for term in terms]
    vectorizer = TfidfVectorizer(vocabulary=vocabulary, ngram_range=(1, 3))
    matrix = vectorizer.fit_transform(filtered.Abstract.tolist())
    weights = np.array([3 if word in priority["high"] else 2 if word in priority["medium"] else 1
                        for word in vectorizer.get_feature_names_out()])
    scores = matrix.dot(weights)
    filtered["Score"] = scores
    filtered = filtered[filtered.Score > np.percentile(scores, 70)]
    return keywords, filtered


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["windows", "references"])
    parser.add_argument("--data", type=Path, default=Path("data/DATA.csv"))
    parser.add_argument("--doi", type=Path, default=Path("data/DATA_doi.xlsx"))
    parser.add_argument("--references", type=Path, default=Path("data/raw_reference.csv"))
    args = parser.parse_args()
    if args.action == "windows":
        windows = build_windows(args.data, args.doi)
        print(f"{len(windows)} windows; {windows.project_id.nunique()} projects; {windows.series_id.nunique()} series")
    else:
        if not args.references.is_file():
            parser.error('')
        keywords, selected = process_references(args.references)
        print(keywords.to_string(index=False))
        print(f"Selected reference records: {len(selected)}")


if __name__ == "__main__":
    main()
