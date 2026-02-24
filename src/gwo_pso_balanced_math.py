import numpy as np
import pandas as pd
from collections import Counter
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import StratifiedKFold
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score


def run_gwo_pso_balanced_math(df, meta_cols):

    # ============================================================
    # 1. PREPARE DATA
    # ============================================================
    df_labeled = df[df["class"] != -1].copy()

    feature_cols = [c for c in df.columns if c not in meta_cols]

    X = df_labeled[feature_cols].fillna(0.0).astype(float)
    y = df_labeled["class"].astype(int)

    # ============================================================
    # 2. BALANCE DATA (PURE PYTHON OVERSAMPLING)
    # ============================================================
    rng = np.random.RandomState(42)
    cls_counts = Counter(y)
    max_count = max(cls_counts.values())

    X_parts = []
    y_parts = []

    for cls, cnt in cls_counts.items():
        rows = X[y == cls]
        if cnt < max_count:
            idx = rng.randint(0, cnt, size=max_count - cnt)
            extra = rows.iloc[idx]
            new_rows = pd.concat([rows, extra], axis=0)
        else:
            new_rows = rows

        X_parts.append(new_rows)
        y_parts.append(pd.Series([cls] * len(new_rows)))

    X_bal = pd.concat(X_parts).reset_index(drop=True)
    y_bal = pd.concat(y_parts).reset_index(drop=True)

    perm = rng.permutation(len(y_bal))
    X_bal = X_bal.iloc[perm].reset_index(drop=True)
    y_bal = y_bal.iloc[perm].reset_index(drop=True)

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_bal.values)

    N, d = X_scaled.shape
    feature_names = feature_cols

    # ============================================================
    # 3. FITNESS FUNCTION
    # ============================================================
    lambda_penalty = 0.1
    Kfold = 3

    def fitness(mask):
        idx = np.where(mask == 1)[0]
        if len(idx) == 0:
            return -999

        Xsel = X_scaled[:, idx]

        skf = StratifiedKFold(n_splits=Kfold, shuffle=True, random_state=42)
        f1s = []

        for tr, va in skf.split(Xsel, y_bal):
            clf = RandomForestClassifier(
                n_estimators=150,
                random_state=42,
                n_jobs=-1
            )
            clf.fit(Xsel[tr], y_bal.iloc[tr])
            preds = clf.predict(Xsel[va])
            f1s.append(f1_score(y_bal.iloc[va], preds, average="weighted"))

        perf = np.mean(f1s)
        penalty = lambda_penalty * (len(idx) / d)
        return perf - penalty

    def binarize(x, thresh=0.5):
        m = (x >= thresh).astype(int)
        if m.sum() == 0:
            m[np.argmax(x)] = 1
        return m

    # ============================================================
    # 4. GWO
    # ============================================================
    def GWO(pop=20, T=15):
        wolves = rng.rand(pop, d)
        fits = np.zeros(pop)

        for i in range(pop):
            fits[i] = fitness(binarize(wolves[i]))

        idx = np.argsort(fits)[::-1]
        wolves, fits = wolves[idx], fits[idx]

        for t in range(T):
            a = 2 * (1 - t / T)
            alpha, beta, delta = wolves[0], wolves[1], wolves[2]

            for i in range(pop):
                X_i = wolves[i]

                r1, r2 = rng.rand(), rng.rand()
                A1 = 2*a*r1 - a
                C1 = 2*r2
                D_alpha = np.abs(C1*alpha - X_i)
                X1 = alpha - A1 * D_alpha

                r1, r2 = rng.rand(), rng.rand()
                A2 = 2*a*r1 - a
                C2 = 2*r2
                D_beta = np.abs(C2*beta - X_i)
                X2 = beta - A2 * D_beta

                r1, r2 = rng.rand(), rng.rand()
                A3 = 2*a*r1 - a
                C3 = 2*r2
                D_delta = np.abs(C3*delta - X_i)
                X3 = delta - A3 * D_delta

                wolves[i] = np.clip((X1 + X2 + X3) / 3, 0, 1)

            for i in range(pop):
                fits[i] = fitness(binarize(wolves[i]))

            idx = np.argsort(fits)[::-1]
            wolves, fits = wolves[idx], fits[idx]

            print(f"GWO Iter {t+1}/{T} - Best fitness: {fits[0]:.4f}")

        return wolves[0], fits[0]

    # ============================================================
    # 5. PSO
    # ============================================================
    def PSO(init_best, pop=20, T=15):
        particles = rng.rand(pop, d)
        particles[0] = init_best.copy()
        velocities = np.zeros_like(particles)

        pbest = particles.copy()
        pbest_fit = np.array([fitness(binarize(p)) for p in pbest])

        gbest = pbest[np.argmax(pbest_fit)].copy()
        gbest_fit = pbest_fit.max()

        w = 0.7
        c1 = 1.5
        c2 = 1.5

        for t in range(T):
            for i in range(pop):
                r1 = rng.rand(d)
                r2 = rng.rand(d)

                velocities[i] = (
                    w * velocities[i]
                    + c1 * r1 * (pbest[i] - particles[i])
                    + c2 * r2 * (gbest - particles[i])
                )

                particles[i] = np.clip(particles[i] + velocities[i], 0, 1)

                f = fitness(binarize(particles[i]))

                if f > pbest_fit[i]:
                    pbest_fit[i] = f
                    pbest[i] = particles[i].copy()

                if f > gbest_fit:
                    gbest_fit = f
                    gbest = particles[i].copy()

            print(f"PSO Iter {t+1}/{T} - Best fitness: {gbest_fit:.4f}")

        return gbest, gbest_fit

    # ============================================================
    # 6. RUN HYBRID
    # ============================================================
    gwo_best, gwo_fit = GWO()
    pso_best, pso_fit = PSO(gwo_best)

    final_mask = binarize(pso_best)
    selected_features = [
        feature_names[i] for i in range(d)
        if final_mask[i] == 1
    ]

    return selected_features, pso_fit