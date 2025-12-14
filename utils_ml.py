from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.model_selection import cross_val_score
from catboost import CatBoostClassifier
from sklearn.base import BaseEstimator, ClassifierMixin
import numpy as np
from sklearn.calibration import CalibratedClassifierCV, calibration_curve
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score
import matplotlib.pyplot as plt


# -------------------------------------------------------------------
# Principal function to automate ML tasks
# -------------------------------------------------------------------

def is_tree_model(model):
    """Détecte si le modèle est un arbre (RandomForest, XGBoost, LightGBM, ExtraTrees...)."""
    name = model.__class__.__name__.lower()
    return any(t in name for t in ["forest", "tree", "boost", "xgb", "lgb"])

def is_catboost(model):
    return isinstance(model, CatBoostClassifier)

def is_linear_model(model):
    """Détecte les modèles linéaires avec besoin de scaling."""
    from sklearn.linear_model import LogisticRegression, LinearRegression, Ridge, Lasso
    return isinstance(model, (LogisticRegression, LinearRegression, Ridge, Lasso))

def run_model(model, X, y, cv=5):
    # Détecter colonnes par type
    cat_features = X.select_dtypes(include=["object"]).columns.tolist()
    bool_features = X.select_dtypes(include=["bool"]).columns.tolist()
    num_features  = X.select_dtypes(include=["int64", "float64"]).columns.tolist()

    # -------------------------------------------------------------------
    # CAS 1 : CatBoost → Pas de preprocessor, il traite tout seul
    # -------------------------------------------------------------------
    if is_catboost(model):
        print("➡️ Mode CatBoost automatique (pas de preprocessing)")
        
        # wrapper pour compatibiliser cross_val_score
        class CatBoostWrapper(BaseEstimator, ClassifierMixin):
            def __init__(self, **params):
                self.model = CatBoostClassifier(**params)
                self.params = params

            def fit(self, X, y):
                cat_cols = X.select_dtypes(include=["object"]).columns.tolist()
                self.model.fit(X, y, cat_features=cat_cols, verbose=0)
                return self

            def predict(self, X):
                return self.model.predict(X)

            def predict_proba(self, X):
                return self.model.predict_proba(X)

        wrapper = CatBoostWrapper(**model.get_params())

        scores = cross_val_score(wrapper, X, y, cv=cv, scoring="f1")
        print("F1:", scores.mean())
        return scores.mean()

    # -------------------------------------------------------------------
    # CAS 2 : Modèles d’arbres (RandomForest, LightGBM, XGBoost)
    # -------------------------------------------------------------------
    if is_tree_model(model):
        print("➡️ Mode arbres détecté (pas de scaling, OHE minimal)")
        
        preprocessor = ColumnTransformer(
            transformers=[
                ("cat", OneHotEncoder(handle_unknown="ignore"), cat_features),
                ("num", "passthrough", num_features),
                ("bool", "passthrough", bool_features)
            ],
            remainder="drop"
        )

        pipe = Pipeline([
            ("preprocess", preprocessor),
            ("model", model)
        ])

        scores = cross_val_score(pipe, X, y, cv=cv, scoring="f1")
        print("F1:", scores.mean())
        return scores.mean()

    # -------------------------------------------------------------------
    # CAS 3 : Modèles linéaires / SVM → Scaling obligatoire
    # -------------------------------------------------------------------
    if is_linear_model(model):
        print("➡️ Mode linéaire détecté (scaling + OHE)")

        preprocessor = ColumnTransformer(
            transformers=[
                ("cat", OneHotEncoder(handle_unknown="ignore"), cat_features),
                ("num", StandardScaler(), num_features),
                ("bool", "passthrough", bool_features)
            ],
            remainder="drop"
        )

        pipe = Pipeline([
            ("preprocess", preprocessor),
            ("model", model)
        ])

        scores = cross_val_score(pipe, X, y, cv=cv, scoring="f1")
        print("F1:", scores.mean())
        return scores.mean()

    # -------------------------------------------------------------------
    # CAS 4 : Modèles inconnus → Préprocessing générique
    # -------------------------------------------------------------------
    print("➡️ Modèle inconnu : application du preprocessing générique (OHE + pas de scaling)")

    preprocessor = ColumnTransformer(
        transformers=[
            ("cat", OneHotEncoder(handle_unknown="ignore"), cat_features),
            ("num", "passthrough", num_features),
            ("bool", "passthrough", bool_features)
        ],
        remainder="drop"
    )

    pipe = Pipeline([
        ("preprocess", preprocessor),
        ("model", model)
    ])

    scores = cross_val_score(pipe, X, y, cv=cv, scoring="f1")
    print("F1:", scores.mean())
    return scores.mean()


def calibrate_classifier(clf, X_calib, y_calib, method='sigmoid', cv='prefit', n_bins=10, plot=True):
    """Calibre un classifieur et renvoie l'objet calibré + métriques.

    Paramètres
    - clf: classifieur (pipeline ou estimator)
    - X_calib, y_calib: données pour ajuste le calibrateur
    - method: 'sigmoid' ou 'isotonic'
    - cv: 'prefit' si clf est déjà entraîné, ou un int pour cross-validation
    - n_bins: bins pour calibration_curve
    - plot: si True, trace la courbe de calibration

    Retourne (calibrated_clf, metrics_dict)
    """
    # Préparer le calibrateur
    calibrator = CalibratedClassifierCV(base_estimator=clf, method=method, cv=cv)

    # Fit: si cv='prefit' et clf n'est pas entraîné, sklearn lèvera une erreur — on laisse remonter
    calibrator.fit(X_calib, y_calib)

    prob_pos = calibrator.predict_proba(X_calib)[:, 1]

    metrics = {
        'brier': float(brier_score_loss(y_calib, prob_pos)),
        'logloss': float(log_loss(y_calib, calibrator.predict_proba(X_calib))),
        'auc': float(roc_auc_score(y_calib, prob_pos))
    }

    if plot:
        frac_pos, mean_pred = calibration_curve(y_calib, prob_pos, n_bins=n_bins, strategy='uniform')
        plt.figure(figsize=(6, 4))
        plt.plot(mean_pred, frac_pos, 's-', label=f'calibrated ({method})')
        plt.plot([0, 1], [0, 1], 'k:', label='perfect')
        plt.xlabel('mean predicted probability')
        plt.ylabel('fraction of positives')
        plt.title(f'Calibration curve ({method}) — Brier: {metrics["brier"]:.4f}')
        plt.legend()
        plt.grid(True)
        plt.show()

    return calibrator, metrics
