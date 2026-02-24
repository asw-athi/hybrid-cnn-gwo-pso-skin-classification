import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import f1_score


def run_gwo_pso_math(df, meta_cols):

    # -------------------------
    # Prepare dataset
    # -------------------------
    df_labeled = df[df["class"] != -1].copy()

    y = df_labeled["class"].values
    X = df_labeled.drop(columns=meta_cols).values

    feature_names = df_labeled.drop(columns=meta_cols).columns.tolist()

    N, d = X.shape

    # ----------------------------------------
    # FITNESS FUNCTION
    # ----------------------------------------
    def fitness(mask, lambda_penalty=0.1, k=3):
        idx = np.where(mask == 1)[0]
        if len(idx) == 0:
            return -999

        Xsel = X[:, idx]
        skf = StratifiedKFold(n_splits=k, shuffle=True, random_state=42)

        f1_scores = []
        for train_idx, val_idx in skf.split(Xsel, y):
            model = RandomForestClassifier(n_estimators=150, random_state=42)
            model.fit(Xsel[train_idx], y[train_idx])
            preds = model.predict(Xsel[val_idx])
            f1 = f1_score(y[val_idx], preds, average="weighted")
            f1_scores.append(f1)

        perf = np.mean(f1_scores)
        penalty = lambda_penalty * (np.sum(mask) / d)
        return perf - penalty

    # ----------------------------------------
    # Binarization
    # ----------------------------------------
    def binarize(x, tau=0.5):
        mask = (x >= tau).astype(int)
        if np.sum(mask) == 0:
            mask[np.argmax(x)] = 1
        return mask

    # ----------------------------------------
    # GWO
    # ----------------------------------------
    def GWO(pop=20, T=15):
        wolves = np.random.rand(pop, d)
        fitness_vals = np.zeros(pop)

        for i in range(pop):
            fitness_vals[i] = fitness(binarize(wolves[i]))

        idx = np.argsort(fitness_vals)[::-1]
        wolves = wolves[idx]
        fitness_vals = fitness_vals[idx]

        for t in range(T):
            a = 2 * (1 - t / T)
            alpha, beta, delta = wolves[0], wolves[1], wolves[2]

            for i in range(pop):
                r1, r2 = np.random.rand(d), np.random.rand(d)

                A1 = 2*a*r1 - a
                C1 = 2*r2
                D_alpha = np.abs(C1*alpha - wolves[i])
                X1 = alpha - A1*D_alpha

                A2 = 2*a*np.random.rand(d) - a
                C2 = 2*np.random.rand(d)
                D_beta = np.abs(C2*beta - wolves[i])
                X2 = beta - A2*D_beta

                A3 = 2*a*np.random.rand(d) - a
                C3 = 2*np.random.rand(d)
                D_delta = np.abs(C3*delta - wolves[i])
                X3 = delta - A3*D_delta

                new_pos = (X1 + X2 + X3) / 3
                wolves[i] = np.clip(new_pos, 0, 1)

            for i in range(pop):
                fitness_vals[i] = fitness(binarize(wolves[i]))

            idx = np.argsort(fitness_vals)[::-1]
            wolves = wolves[idx]
            fitness_vals = fitness_vals[idx]

            print(f"GWO Iter {t+1}/{T} - Best fitness:", fitness_vals[0])

        return wolves[0], fitness_vals[0]

    # ----------------------------------------
    # PSO
    # ----------------------------------------
    def PSO(init_best, pop=20, T=15):
        particles = np.random.rand(pop, d)
        particles[0] = init_best.copy()

        velocities = np.zeros((pop, d))
        pbest = particles.copy()
        pbest_fit = np.array([fitness(binarize(p)) for p in pbest])

        gbest = pbest[np.argmax(pbest_fit)]
        gbest_fit = np.max(pbest_fit)

        w = 0.7
        c1 = 1.5
        c2 = 1.5

        for t in range(T):
            for i in range(pop):
                r1, r2 = np.random.rand(d), np.random.rand(d)

                velocities[i] = (
                    w * velocities[i]
                    + c1 * r1 * (pbest[i] - particles[i])
                    + c2 * r2 * (gbest - particles[i])
                )

                particles[i] += velocities[i]
                particles[i] = np.clip(particles[i], 0, 1)

                f = fitness(binarize(particles[i]))

                if f > pbest_fit[i]:
                    pbest_fit[i] = f
                    pbest[i] = particles[i].copy()

                if f > gbest_fit:
                    gbest_fit = f
                    gbest = particles[i].copy()

            print(f"PSO Iter {t+1}/{T} - Best fitness:", gbest_fit)

        return gbest, gbest_fit

    # RUN HYBRID
    gwo_best, gwo_fit = GWO()
    pso_best, pso_fit = PSO(gwo_best)

    final_mask = binarize(pso_best)
    selected_features = [
        feature_names[i] for i in range(d) if final_mask[i] == 1
    ]

    return selected_features, pso_fit