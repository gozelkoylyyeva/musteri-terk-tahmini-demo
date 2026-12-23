"""Güncel grup notebook'uyla aynı eğitim ve karar politikası."""
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
FEATURES = ["gender","SeniorCitizen","Partner","Dependents","tenure","PhoneService",
            "MultipleLines","InternetService","OnlineSecurity","OnlineBackup","DeviceProtection",
            "TechSupport","StreamingTV","StreamingMovies","Contract","PaperlessBilling",
            "PaymentMethod","MonthlyCharges","TotalCharges"]
NUM = ["tenure", "MonthlyCharges", "TotalCharges"]
INTERNET_FIELDS = ["OnlineSecurity","OnlineBackup","DeviceProtection","TechSupport","StreamingTV","StreamingMovies"]
THRESHOLD = .20

def profile(new=True):
    return dict(gender="Female", SeniorCitizen=0, Partner="No" if new else "Yes",
        Dependents="No", tenure=3 if new else 60, PhoneService="Yes", MultipleLines="No",
        InternetService="Fiber optic" if new else "DSL", OnlineSecurity="No" if new else "Yes",
        OnlineBackup="No" if new else "Yes", DeviceProtection="No" if new else "Yes",
        TechSupport="No" if new else "Yes", StreamingTV="No", StreamingMovies="No",
        Contract="Month-to-month" if new else "Two year", PaperlessBilling="Yes",
        PaymentMethod="Electronic check" if new else "Bank transfer (automatic)",
        MonthlyCharges=95.0 if new else 55.0, TotalCharges=285.0 if new else 3300.0)

def customer_frame(values):
    """Geçerli hizmet kombinasyonları ve modelin beklediği kolon sırası."""
    data = dict(values)
    if data["PhoneService"] == "No":
        data["MultipleLines"] = "No phone service"
    if data["InternetService"] == "No":
        for field in INTERNET_FIELDS:
            data[field] = "No internet service"
    if data["tenure"] == 0:
        data["TotalCharges"] = 0.0
    return pd.DataFrame([data], columns=FEATURES)

def campaign(p):
    """Notebook: maksimum beklenen net fayda; eşitlikte ilk seçenek."""
    gains = np.round([0, p * 5 - 2, p * 10 - 5], 12)
    i = int(np.argmax(gains))
    return ["Temas kurma", "Düşük maliyetli iletişim", "Kişiye özel teklif"][i], float(gains[i])

def load_or_train():
    """Kaydedilmiş model öncelikli; yoksa yalnız eğitim setinde aynı kalibrasyonu kur."""
    import joblib
    path = ROOT / "xgboost_isotonic.joblib"
    if path.exists():
        return joblib.load(path), "Kaydedilmiş model"
    from sklearn.model_selection import train_test_split, StratifiedKFold
    from sklearn.compose import ColumnTransformer
    from sklearn.preprocessing import StandardScaler, OneHotEncoder
    from sklearn.calibration import CalibratedClassifierCV
    from imblearn.pipeline import Pipeline
    from xgboost import XGBClassifier

    df = pd.read_csv(ROOT / "WA_Fn-UseC_-Telco-Customer-Churn.csv")
    assert df.shape == (7043,21) and df.customerID.nunique() == 7043
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    missing = df["TotalCharges"].isna()
    assert missing.sum() == 11 and df.loc[missing,"tenure"].eq(0).all()
    df.loc[missing,"TotalCharges"] = 0
    y = df["Churn"].map({"Yes":1,"No":0})
    X = df[FEATURES]
    Xtr, _, ytr, _ = train_test_split(X, y, test_size=.20, random_state=42, stratify=y)
    assert Xtr.shape == (5634,19) and ytr.sum() == 1495
    cat = Xtr.select_dtypes(include=["object","category","string"]).columns.tolist()
    prep = ColumnTransformer([
        ("sayisal", StandardScaler(), NUM),
        ("ikili", "passthrough", ["SeniorCitizen"]),
        ("kategorik", OneHotEncoder(drop="first",handle_unknown="ignore",sparse_output=False),cat)
    ], remainder="drop", verbose_feature_names_out=False)
    base = Pipeline([("on_isleme", prep), ("smote", "passthrough"),
        ("model", XGBClassifier(n_estimators=400,max_depth=3,learning_rate=.05,
                    eval_metric="logloss",random_state=42,n_jobs=1))])
    inner = StratifiedKFold(5, shuffle=True, random_state=43)
    iso = CalibratedClassifierCV(estimator=base,method="isotonic",cv=inner,ensemble=True,n_jobs=1)
    iso.fit(Xtr,ytr)
    joblib.dump(iso,path)
    return iso,"Notebook yöntemiyle yeniden eğitilen model"

def probability(model, frame):
    return float(model.predict_proba(frame)[0,list(model.classes_).index(1)])
