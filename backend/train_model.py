import re
from pathlib import Path
from xml.parsers.expat import model

import joblib
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline, FeatureUnion
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix


# ===============================
# CONFIG (matches your dataset)
# ===============================
DATA_PATH = Path("data/AI_Human.csv")   # <-- update if needed
TEXT_COL = "text_content"
LABEL_COL = "label"
MODEL_OUT = Path("models/ai_detector_pipeline.pkl")

TEST_SIZE = 0.12
SEED = 42
MAX_ROWS = 120000   # set None for full dataset


# ===============================
# TEXT CLEANING
# ===============================
def basic_clean(text: str) -> str:
    if not isinstance(text, str):
        return ""
    text = re.sub(r"\s+", " ", text).strip()
    return text


# ===============================
# LOAD DATASET
# ===============================
def load_dataset():
    df = pd.read_csv(DATA_PATH)

    if TEXT_COL not in df.columns or LABEL_COL not in df.columns:
        raise ValueError(
            f"Dataset must contain '{TEXT_COL}' and '{LABEL_COL}'. "
            f"Found: {list(df.columns)}"
        )

    df = df[[TEXT_COL, LABEL_COL]].dropna()
    df[TEXT_COL] = df[TEXT_COL].map(basic_clean)
    df[LABEL_COL] = df[LABEL_COL].astype(int)

    if MAX_ROWS and MAX_ROWS < len(df):
        df = (
            df.groupby(LABEL_COL, group_keys=False)
              .apply(lambda x: x.sample(
                  n=min(len(x), MAX_ROWS // 2),
                  random_state=SEED
              ))
              .sample(frac=1.0, random_state=SEED)
              .reset_index(drop=True)
        )

    return df


# ===============================
# MODEL PIPELINE
# ===============================
def build_pipeline():
    word_tfidf = TfidfVectorizer(
        ngram_range=(1, 2),
        min_df=3,
        max_df=0.95,
        sublinear_tf=True,
        strip_accents="unicode",
        lowercase=True,
    )

    char_tfidf = TfidfVectorizer(
        analyzer="char_wb",
        ngram_range=(3, 5),
        min_df=3,
        max_df=0.95,
        sublinear_tf=True,
    )

    features = FeatureUnion([
        ("word", word_tfidf),
        ("char", char_tfidf),
    ])

    clf = LogisticRegression(
        max_iter=2000,
        n_jobs=-1,
        class_weight="balanced",
        solver="lbfgs",
    )

    return Pipeline([
        ("features", features),
        ("clf", clf),
    ])


# ===============================
# MAIN
# ===============================
def main():
    print("[+] Loading dataset...")
    df = load_dataset()

    X = df[TEXT_COL].values
    y = df[LABEL_COL].values

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        random_state=SEED,
        stratify=y
    )

    print(f"[+] Training samples: {len(X_train):,}")
    print(f"[+] Testing samples : {len(X_test):,}")

    model = build_pipeline()
    model.fit(X_train, y_train)

    preds = model.predict(X_test)

    print("Accuracy: {:.4f}".format((y_test == preds).mean()))
    print("\n=== Classification Report (1 = AI, 0 = Human) ===")
    print(classification_report(y_test, preds, digits=4))

    print("\n=== Confusion Matrix ===")
    print(confusion_matrix(y_test, preds))

    MODEL_OUT.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, MODEL_OUT)
    print(f"\n[✓] Model saved to: {MODEL_OUT}")

    MODEL_OUT.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, MODEL_OUT)
    print(f"\n[✓] Model saved to: {MODEL_OUT}")


if __name__ == "__main__":
    main()

