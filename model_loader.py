"""
Version-resilient artifact loader for Bangladesh House Price Predictor.

Tries to load serialized scikit-learn artifacts from `models/`. If loading fails
(for example due to scikit-learn/NumPy/pickle ABI mismatches such as
`TypeError: __cinit__() takes exactly 4 positional arguments (3 given)`), or if
a scikit-learn version mismatch warning is detected, cleanly rebuilds the exact
same RandomForestRegressor and LabelEncoders from `data/processed/house_dataset1.csv`.
"""
import os
import warnings
import joblib
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

try:
    from sklearn.exceptions import InconsistentVersionWarning
except ImportError:  # pragma: no cover
    InconsistentVersionWarning = None


FEATURE_COLUMNS = ["Bedrooms", "Bathrooms", "Floor_area", "CityE", "LocationE"]
TARGET_COLUMN = "Price_in_taka"


def build_artifacts_from_dataset(base_dir):
    """Deterministically train encoders and RandomForestRegressor from processed CSV."""
    dataset_path = os.path.join(base_dir, "data", "processed", "house_dataset1.csv")
    if not os.path.exists(dataset_path):
        raise FileNotFoundError(
            f"Training dataset not found for artifact rebuild: {dataset_path}"
        )

    df = pd.read_csv(dataset_path)

    city_classes = sorted(df["City"].dropna().astype(str).unique())
    loc_classes = sorted(df["Location"].dropna().astype(str).unique())

    city_encoder = LabelEncoder()
    city_encoder.fit(city_classes)

    loc_encoder = LabelEncoder()
    loc_encoder.fit(loc_classes)

    city_map = {name: idx for idx, name in enumerate(city_classes)}
    loc_map = {name: idx for idx, name in enumerate(loc_classes)}

    # Match notebooks/03_final_model_training.ipynb encoding (missing values sort last)
    encoded_df = pd.DataFrame({
        "Bedrooms": df["Bedrooms"].astype(float),
        "Bathrooms": df["Bathrooms"].astype(float),
        "Floor_area": df["Floor_area"].astype(float),
        "CityE": df["City"].map(city_map).fillna(len(city_classes)).astype(int),
        "LocationE": df["Location"].map(loc_map).fillna(len(loc_classes)).astype(int),
    })

    X = encoded_df[FEATURE_COLUMNS]
    y = df[TARGET_COLUMN]

    X_train, _, y_train, _ = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    model = RandomForestRegressor(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)

    return model, city_encoder, loc_encoder


def _load_pickles_strict(base_dir):
    """Load pre-trained pickles only if compatible with the installed scikit-learn."""
    model_path = os.path.join(base_dir, "models", "model.pkl")
    city_enc_path = os.path.join(base_dir, "models", "label_encoder_city.pkl")
    loc_enc_path = os.path.join(base_dir, "models", "label_encoder_location.pkl")

    for path in (model_path, city_enc_path, loc_enc_path):
        if not os.path.exists(path):
            raise FileNotFoundError(f"Missing artifact: {path}")

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        model = joblib.load(model_path)
        city_encoder = joblib.load(city_enc_path)
        loc_encoder = joblib.load(loc_enc_path)

    for w in caught:
        if InconsistentVersionWarning is not None and issubclass(
            w.category, InconsistentVersionWarning
        ):
            raise RuntimeError(f"scikit-learn version mismatch: {w.message}")

    # Sanity-check a single prediction to catch silent Cython/ABI incompatibilities
    sample_city = city_encoder.transform([str(city_encoder.classes_[0])])[0]
    sample_loc = loc_encoder.transform([str(loc_encoder.classes_[0])])[0]
    sample_df = pd.DataFrame([{
        "Bedrooms": 3.0,
        "Bathrooms": 3.0,
        "Floor_area": 1500.0,
        "CityE": sample_city,
        "LocationE": sample_loc,
    }])
    model.predict(sample_df)

    return model, city_encoder, loc_encoder


def load_model_artifacts(base_dir=None):
    """
    Return `(model, city_encoder, loc_encoder, source)` where `source` is
    `"pickle"` when loaded cleanly from disk or `"rebuilt"` when transparently
    regenerated from `data/processed/house_dataset1.csv`.
    """
    if base_dir is None:
        base_dir = os.path.dirname(os.path.abspath(__file__))

    try:
        model, city_encoder, loc_encoder = _load_pickles_strict(base_dir)
        return model, city_encoder, loc_encoder, "pickle"
    except Exception:
        model, city_encoder, loc_encoder = build_artifacts_from_dataset(base_dir)
        return model, city_encoder, loc_encoder, "rebuilt"
