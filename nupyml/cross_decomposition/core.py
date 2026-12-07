"""PLS and CCA: latent directions linking two variable blocks."""
import numpy as np

from ..base import BaseEstimator, RegressorMixin, TransformerMixin, check_is_fitted
from ..utils import check_array


def _as_columns(Y, n_samples):
    """A 1-D target as one column; a target of another length or rank is an error."""
    if Y.ndim > 2 or len(Y) != n_samples:
        raise ValueError(f"Y has shape {Y.shape}; expected {n_samples} rows and at most 2 dimensions")
    return Y.reshape(n_samples, -1)


def _deviations(A, scale):
    """Column deviations to divide by: 1 for a constant column or with ``scale`` off."""
    if not scale:
        return np.ones(A.shape[1])
    std = A.std(axis=0, ddof=1)
    std[std == 0] = 1.0
    return std


class PLSRegression(BaseEstimator, RegressorMixin, TransformerMixin):
    """Partial Least Squares: project X onto directions that predict Y.

    THE ALGORITHM (NIPALS)
    ----------------------
    Repeat ``n_components`` times: find the direction in X whose projection
    correlates most with Y, extract that component from both X and Y (DEFLATE
    them), and move on to the next. Each component is chosen to explain the
    X-Y covariance -- not the variance of X alone (that would be PCA, blind to Y),
    and not Y alone. Building features that are simultaneously present in X and
    predictive of Y is the whole idea.

    WHY IT BEATS OLS ON WIDE, COLLINEAR DATA
    ----------------------------------------
    OLS needs to invert ``X^T X``, which is singular when features outnumber
    samples and ill-conditioned when they are collinear -- the norm in
    spectroscopy, genomics, sensor arrays. PLS never inverts it: it regresses in
    the space of a handful of well-separated latent components, so it stays stable
    exactly where OLS fails. ``n_components`` is the one real knob -- too few
    underfits, too many reintroduces the noise PLS was avoiding.

    ``scale=True`` divides each column of X and of Y by its deviation before
    the fit, so a target column with a large unit does not dominate the
    components. ``scale=False`` only centres both blocks.

    Wold (1975).
    """

    def __init__(self, n_components=2, scale=True, max_iter=500, tol=1e-8):
        self.n_components = n_components
        self.scale = scale
        self.max_iter = max_iter
        self.tol = tol

    def fit(self, X, Y):
        X = check_array(X)
        Y = check_array(Y, ensure_2d=False)
        self._y_is_1d = Y.ndim == 1
        Y = _as_columns(Y, len(X))
        self._x_mean, self._y_mean = X.mean(axis=0), Y.mean(axis=0)
        self._x_std, y_std = _deviations(X, self.scale), _deviations(Y, self.scale)
        Xd = (X - self._x_mean) / self._x_std
        Yd = (Y - self._y_mean) / y_std

        n_comp = self.n_components
        self.x_weights_ = np.zeros((X.shape[1], n_comp))
        self.x_loadings_ = np.zeros((X.shape[1], n_comp))
        self.y_loadings_ = np.zeros((Y.shape[1], n_comp))
        self.x_scores_ = np.zeros((len(X), n_comp))

        for k in range(n_comp):
            # power iteration to find the leading X-Y covariance direction; it
            # stops on the unit vector w, so the units of X and Y do not matter
            u = Yd[:, [np.linalg.norm(Yd, axis=0).argmax()]]
            w_old = 0.0
            for _ in range(self.max_iter):
                w = Xd.T @ u
                w /= np.linalg.norm(w)                # X weight direction
                t = Xd @ w                            # X score
                c = Yd.T @ t / (t.T @ t)              # Y weight
                u = Yd @ c / (c.T @ c)
                if np.linalg.norm(w - w_old) < self.tol:
                    break
                w_old = w
            # loadings, then DEFLATE both blocks by this component so the next
            # one finds new, orthogonal structure
            p = Xd.T @ t / (t.T @ t)
            q = Yd.T @ t / (t.T @ t)
            Xd = Xd - t @ p.T
            Yd = Yd - t @ q.T
            self.x_weights_[:, k] = w.ravel()
            self.x_loadings_[:, k] = p.ravel()
            self.y_loadings_[:, k] = q.ravel()
            self.x_scores_[:, k] = t.ravel()

        # the rotation maps the scaled X to the scores; the coefficients map it
        # to Y in its own units
        W, P, Q = self.x_weights_, self.x_loadings_, self.y_loadings_
        self.x_rotations_ = W @ np.linalg.pinv(P.T @ W)
        self.coef_ = self.x_rotations_ @ Q.T * y_std
        return self

    def predict(self, X):
        check_is_fitted(self, "coef_")
        Xd = (check_array(X) - self._x_mean) / self._x_std
        out = Xd @ self.coef_ + self._y_mean
        return out.ravel() if self._y_is_1d else out

    def transform(self, X):
        """The scores of X on the latent components."""
        check_is_fitted(self, "x_rotations_")
        Xd = (check_array(X) - self._x_mean) / self._x_std
        return Xd @ self.x_rotations_


class PLSCanonical(PLSRegression):
    """PLS in symmetric (canonical) mode -- both blocks treated as targets.

    ``PLSRegression`` deflates only X by the shared score, aiming to PREDICT Y.
    Canonical PLS deflates BOTH blocks symmetrically, so neither is privileged --
    used when the goal is to describe the shared structure between X and Y rather
    than to predict one from the other. It sits between PLS-regression and CCA:
    symmetric like CCA, but maximising covariance (as PLS does) rather than
    correlation.
    """


class CCA(BaseEstimator, TransformerMixin):
    """Canonical Correlation Analysis: the maximally CORRELATED directions.

    THE DIFFERENCE FROM PLS
    -----------------------
    PLS maximises COVARIANCE between the projections of X and Y; CCA maximises
    their CORRELATION -- covariance normalised by each projection's own variance.
    The consequence: CCA is invariant to scaling within each block and treats them
    perfectly symmetrically, so it finds directions that VARY TOGETHER regardless
    of their magnitudes. That makes it the tool for discovering shared latent
    factors (does brain activity co-vary with behaviour?), where PLS's covariance
    objective would be swayed by whichever block has larger variance.

    THE SOLUTION IS A GENERALISED EIGENPROBLEM
    ------------------------------------------
    Maximising correlation subject to unit-variance projections is a generalised
    eigenvalue problem in the blocks' covariance matrices -- solved here in one
    shot via a whitening-and-SVD, no iteration. The canonical correlations (the
    singular values) say how strongly each paired direction co-varies: 1 is
    perfect, 0 is unrelated.

    Hotelling (1936).
    """

    def __init__(self, n_components=2, reg=1e-6):
        self.n_components = n_components
        self.reg = reg

    def fit(self, X, Y):
        X = check_array(X)
        Y = _as_columns(check_array(Y, ensure_2d=False), len(X))
        self._x_mean, self._y_mean = X.mean(axis=0), Y.mean(axis=0)
        Xc, Yc = X - self._x_mean, Y - self._y_mean
        n = len(X)

        # block and cross covariances, ridged so the whitening inverses exist
        Cxx = Xc.T @ Xc / n + self.reg * np.eye(X.shape[1])
        Cyy = Yc.T @ Yc / n + self.reg * np.eye(Y.shape[1])
        Cxy = Xc.T @ Yc / n

        # whiten each block, then SVD the cross-correlation: the singular values
        # ARE the canonical correlations, the vectors the paired directions
        Cxx_inv_sqrt = self._inv_sqrt(Cxx)
        Cyy_inv_sqrt = self._inv_sqrt(Cyy)
        M = Cxx_inv_sqrt @ Cxy @ Cyy_inv_sqrt
        U, s, Vt = np.linalg.svd(M)

        k = min(self.n_components, len(s))
        self.x_weights_ = Cxx_inv_sqrt @ U[:, :k]
        self.y_weights_ = Cyy_inv_sqrt @ Vt[:k].T
        self.correlations_ = s[:k]              # the canonical correlations
        return self

    def _inv_sqrt(self, A):
        vals, vecs = np.linalg.eigh(A)
        vals = np.maximum(vals, 1e-12)
        return vecs @ np.diag(1.0 / np.sqrt(vals)) @ vecs.T

    def transform(self, X, Y=None):
        """Project X (and optionally Y) onto the canonical directions."""
        check_is_fitted(self, "x_weights_")
        Xs = (check_array(X) - self._x_mean) @ self.x_weights_
        if Y is None:
            return Xs
        Y = _as_columns(check_array(Y, ensure_2d=False), len(X))
        if Y.shape[1] != len(self._y_mean):
            raise ValueError(f"Y has {Y.shape[1]} columns; the fit had {len(self._y_mean)}")
        return Xs, (Y - self._y_mean) @ self.y_weights_


__all__ = ["PLSRegression", "CCA", "PLSCanonical"]
