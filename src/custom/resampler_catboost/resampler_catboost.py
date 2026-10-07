import numpy as np
from scipy import sparse

from sklearn.base import BaseEstimator, clone
from sklearn.preprocessing import OneHotEncoder

class ENNCatboost(BaseEstimator):
    def __init__(self, resampler, cat_indices):
        self.resampler = resampler
        self.cat_indices = cat_indices

    def fit_resample(self,X, y):

        X_array = X.to_numpy() if hasattr(X, "to_numpy") else np.asarray(X)
        cat_indices = np.asarray(
            self.cat_indices,
            dtype=int,
        )

        indices = np.arange(X_array.shape[1])
        num_indices = np.setdiff1d(indices, cat_indices)

        # Colunas modificadas por Imputer/Scaler
        X_num = X_array[:, num_indices].astype(np.float64, copy=False)
        # X_num = X_array[:, num_indices]

        self.encoder_ = OneHotEncoder(
            handle_unknown="ignore",
            sparse_output=True,
            dtype=np.float64,
        )

        X_cat_ohe = self.encoder_.fit_transform(
            X_array[:, cat_indices]
        )

        # Representação temporária para ENN: converter manualmente para formato esparso
        X_for_enn = sparse.hstack(
            [
                sparse.csr_matrix(X_num),
                X_cat_ohe,
            ],
            format="csr",
        )

        self.resampler.fit_resample(X_for_enn, y)

        # Retomar os índices originais após aplicar re-amostragem
        sample_indices_ = self.resampler.sample_indices_

        # Reverter as colunas com tipos numéricos e categóricos
        if hasattr(X, "iloc"):
            X_resampled = X.iloc[sample_indices_].copy()    
        else:
            X_resampled = X[sample_indices_]
        if hasattr(y, "iloc"):
            y_resampled = y.iloc[sample_indices_].copy()
        else:
            y_resampled = y[sample_indices_]

        return X_resampled, y_resampled

class SMOTEENNCatboost(BaseEstimator):

    def __init__(self,   smotenc, enn, cat_indices):
        self.smotenc = smotenc
        self.enn = enn
        self.cat_indices = cat_indices

    def fit_resample(self, X, y):
        self.smotenc_ = clone(self.smotenc)
        self.enn_ = clone(self.enn)

        cat_indices = np.asarray(
            self.cat_indices,
            dtype=int,
        )

        # 1. Oversampling com SMOTENC
        X_smote, y_smote = self.smotenc_.fit_resample(X, y)

        X_smote_array = (
            X_smote.to_numpy()
            if hasattr(X_smote, "to_numpy")
            else np.asarray(X_smote)
        )

        indices = np.arange(X_smote_array.shape[1])
        num_indices = np.setdiff1d(indices, cat_indices)

        X_num = X_smote_array[:, num_indices].astype(
            np.float64,
            copy=False,
        )

        self.encoder_ = OneHotEncoder(
            handle_unknown="ignore",
            sparse_output=True,
            dtype=np.float64,
        )

        X_cat_ohe = self.encoder_.fit_transform(
            X_smote_array[:, cat_indices]
        )

        # Representação temporária para ENN: converter manualmente para formato esparso
        X_for_enn = sparse.hstack(
            [
                sparse.csr_matrix(X_num),
                X_cat_ohe,
            ],
            format="csr",
        )

        # 2. Limpeza com Edited Nearest Neighbours (ENN)
        self.enn_.fit_resample(X_for_enn, y_smote)

        # Retomar os índices originais após aplicar re-amostragem
        self.sample_indices_ = self.enn_.sample_indices_

        if hasattr(X_smote, "iloc"):
            X_resampled = X_smote.iloc[self.sample_indices_].copy()
        else:
            X_resampled = X_smote[self.sample_indices_]
        if hasattr(y_smote, "iloc"):
            y_resampled = y_smote.iloc[self.sample_indices_].copy()
        else:
            y_resampled = y_smote[self.sample_indices_]

        return X_resampled, y_resampled