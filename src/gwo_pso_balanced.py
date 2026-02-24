import numpy as np
import pandas as pd
from collections import Counter

from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.ensemble import RandomForestClassifier


def run_gwo_pso_balanced_feature_selection(
    df,
    meta_cols,
    use_smote_if_available=True,
    RANDOM_STATE=42,
    N_FOLDS=3,
    LAMBDA=0.1,
    N_WOLVES=20,
    GWO_ITER=15,
    N_PARTICLES=20,
    PSO_ITER=15,
    W_INERTIA=0.7,
    C1=1.5,
    C2=1.5,
):

    feat_cols = [c for c in df.columns if c not in meta_cols]

    df_labeled = df[df["class"] != -1].copy()
    X_full = df_labeled[feat_cols].fillna(0.0).astype(float)
    y_full = df_labeled["class"].astype(int)

    # ---------- Balance data ----------
    try:
        if use_smote_if_available:
            from imblearn.over_sampling import SMOTE
            sm = SMOTE(random_state=RANDOM_STATE)
            X_bal, y_bal = sm.fit_resample(X_full, y_full)
        else:
            raise ImportError
    except Exception:
        # random oversampling fallback
        counts = Counter(y_full)
        max_count = max(counts.values())
        parts = []
        labels = []
        rng = np.random.RandomState(RANDOM_STATE)

        for cls, cnt in counts.items():
            rows = X_full[y_full == cls]
            if cnt < max_count:
                idx = rng.randint(0, cnt, size=(max_count - cnt))
                extra = rows.iloc[idx]
                new_rows = pd.concat([rows, extra], axis=0)
            else:
                new_rows = rows
            parts.append(new_rows)
            labels.append(pd.Series([cls] * new_rows.shape[0]))

        X_bal = pd.concat(parts, axis=0).reset_index(drop=True)
        y_bal = pd.concat(labels, axis=0).reset_index(drop=True)

        perm = rng.permutation(len(y_bal))
        X_bal = X_bal.iloc[perm].reset_index(drop=True)
        y_bal = y_bal.iloc[perm].reset_index(drop=True)

    X_arr = X_bal.values
    y_arr = y_bal.values
    n_features = X_arr.shape[1]

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_arr)

    # ---------- Fitness ----------
    def evaluate_mask(mask):
        if mask.sum() == 0:
            return 0.0

        idx = np.where(mask == 1)[0]
        X_sel = X_scaled[:, idx]

        clf = RandomForestClassifier(
            n_estimators=150,
            random_state=RANDOM_STATE,
            n_jobs=-1
        )

        skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=RANDOM_STATE)
        scores = cross_val_score(clf, X_sel, y_arr, cv=skf, scoring="f1_weighted", n_jobs=-1)

        mean_f1 = scores.mean()
        frac = len(idx) / n_features
        return mean_f1 - LAMBDA * frac

    def continuous_to_mask(pos, threshold=0.5):
        mask = (pos >= threshold).astype(int)
        if mask.sum() == 0:
            mask[np.argmax(pos)] = 1
        return mask

    rng = np.random.RandomState(RANDOM_STATE)

    # ---------- GWO ----------
    wolves_pos = rng.rand(N_WOLVES, n_features)

    def eval_positions(positions):
        fits = []
        for pos in positions:
            mask = continuous_to_mask(pos)
            fits.append(evaluate_mask(mask))
        return np.array(fits)

    wolves_fit = eval_positions(wolves_pos)

    def update_abc(wolves_pos, wolves_fit):
        idx_sorted = np.argsort(-wolves_fit)
        alpha = wolves_pos[idx_sorted[0]].copy()
        beta  = wolves_pos[idx_sorted[1]].copy() if len(idx_sorted) > 1 else alpha.copy()
        delta = wolves_pos[idx_sorted[2]].copy() if len(idx_sorted) > 2 else alpha.copy()
        return alpha, beta, delta

    alpha, beta, delta = update_abc(wolves_pos, wolves_fit)
    best_gwo_fit = wolves_fit.max()

    for t in range(GWO_ITER):
        a = 2 - 2 * (t / (GWO_ITER - 1 + 1e-9))

        for i in range(N_WOLVES):
            X_i = wolves_pos[i].copy()

            r1, r2 = rng.rand(), rng.rand()
            A1 = 2 * a * r1 - a
            C1_g = 2 * r2
            D_alpha = np.abs(C1_g * alpha - X_i)
            X1 = alpha - A1 * D_alpha

            r1, r2 = rng.rand(), rng.rand()
            A2 = 2 * a * r1 - a
            C2_g = 2 * r2
            D_beta = np.abs(C2_g * beta - X_i)
            X2 = beta - A2 * D_beta

            r1, r2 = rng.rand(), rng.rand()
            A3 = 2 * a * r1 - a
            C3 = 2 * r2
            D_delta = np.abs(C3 * delta - X_i)
            X3 = delta - A3 * D_delta

            X_new = (X1 + X2 + X3) / 3.0
            wolves_pos[i] = np.clip(X_new, 0.0, 1.0)

        wolves_fit = eval_positions(wolves_pos)
        alpha, beta, delta = update_abc(wolves_pos, wolves_fit)

        if wolves_fit.max() > best_gwo_fit:
            best_gwo_fit = wolves_fit.max()

    # ---------- PSO ----------
    idx_sorted = np.argsort(-wolves_fit)
    top_wolves = wolves_pos[idx_sorted[:N_PARTICLES]] if len(idx_sorted) >= N_PARTICLES else wolves_pos.copy()

    particles_pos = top_wolves.copy()
    particles_vel = rng.uniform(-0.1, 0.1, size=particles_pos.shape)

    pbest_pos = particles_pos.copy()
    pbest_fit = eval_positions(pbest_pos)

    gbest_idx = np.argmax(pbest_fit)
    gbest_pos = pbest_pos[gbest_idx].copy()
    gbest_fit = pbest_fit[gbest_idx]

    for it in range(PSO_ITER):
        for i in range(len(particles_pos)):
            r1 = rng.rand(n_features)
            r2 = rng.rand(n_features)

            particles_vel[i] = (
                W_INERTIA * particles_vel[i]
                + C1 * r1 * (pbest_pos[i] - particles_pos[i])
                + C2 * r2 * (gbest_pos - particles_pos[i])
            )

            particles_pos[i] = np.clip(particles_pos[i] + particles_vel[i], 0.0, 1.0)

        fitnesses = eval_positions(particles_pos)

        better = fitnesses > pbest_fit
        pbest_fit[better] = fitnesses[better]
        pbest_pos[better] = particles_pos[better]

        if pbest_fit.max() > gbest_fit:
            gbest_fit = pbest_fit.max()
            gbest_pos = pbest_pos[np.argmax(pbest_fit)].copy()

    final_mask = continuous_to_mask(gbest_pos)
    selected_idx = np.where(final_mask == 1)[0]
    final_features = [feat_cols[i] for i in selected_idx]

    return final_features, gbest_fit