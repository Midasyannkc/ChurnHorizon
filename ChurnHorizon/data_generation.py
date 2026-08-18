"""
Generates a synthetic Google Play Store-style app dataset for survival
analysis: one row per app, with a "time to churn" (months until the app
was pulled from the store or stopped receiving updates, treated here as a
proxy for app death) and a churn event indicator. Apps still active at the
end of the observation window are right-censored, exactly the situation
Cox proportional hazards is built to handle correctly (unlike a plain
regression, which would have to either drop still-active apps or treat
"still alive" as a wrong answer).
"""

import csv
import random
from pathlib import Path

random.seed(7)

OUTPUT_DIR = Path(__file__).resolve().parent / "data"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

CATEGORIES = ["Games", "Productivity", "Social", "Finance", "Health & Fitness",
              "Education", "Photography", "Shopping", "Entertainment", "Travel"]

CONTENT_RATINGS = ["Everyone", "Teen", "Mature 17+"]

OBSERVATION_WINDOW_MONTHS = 48  # 4-year observation window


def sample_rating(category):
    base = 3.6
    if category in ("Games", "Productivity", "Education"):
        base += 0.25
    return round(min(5.0, max(1.0, random.gauss(base, 0.55))), 1)


def sample_installs():
    buckets = [1000, 5000, 10000, 50000, 100000, 500000, 1000000, 5000000, 10000000]
    weights = [0.22, 0.20, 0.16, 0.14, 0.10, 0.08, 0.06, 0.03, 0.01]
    return random.choices(buckets, weights=weights)[0]


def churn_hazard_multiplier(rating, installs, price, days_since_update, category):
    mult = 1.0
    mult *= max(0.3, 1.6 - (rating - 3.0) * 0.35)
    mult *= max(0.4, 1.3 - (installs / 5_000_000) * 0.3)
    mult *= 1.0 + (price > 0) * 0.25
    mult *= 1.0 + min(1.0, days_since_update / 365) * 0.4
    if category in ("Games", "Entertainment"):
        mult *= 1.15
    return mult


def generate_apps(n=1500):
    rows = []
    for i in range(1, n + 1):
        category = random.choice(CATEGORIES)
        rating = sample_rating(category)
        installs = sample_installs()
        price = random.choices([0.0, 0.99, 1.99, 2.99, 4.99, 9.99], weights=[0.82, 0.06, 0.05, 0.04, 0.02, 0.01])[0]
        content_rating = random.choices(CONTENT_RATINGS, weights=[0.75, 0.18, 0.07])[0]
        days_since_update = random.randint(0, 900)
        size_mb = round(random.uniform(3, 250), 1)

        hazard_mult = churn_hazard_multiplier(rating, installs, price, days_since_update, category)
        base_monthly_hazard = 0.008
        simulated_survival_time = random.expovariate(base_monthly_hazard * hazard_mult)

        if simulated_survival_time >= OBSERVATION_WINDOW_MONTHS:
            duration_months = OBSERVATION_WINDOW_MONTHS
            churned = 0
        else:
            duration_months = round(simulated_survival_time, 1)
            churned = 1

        rows.append({
            "app_id": f"APP{i:05d}",
            "category": category,
            "rating": rating,
            "installs": installs,
            "price": price,
            "content_rating": content_rating,
            "days_since_update": days_since_update,
            "size_mb": size_mb,
            "duration_months": duration_months,
            "churned": churned,
        })
    return rows


def write_csv(rows, path, fieldnames):
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote {len(rows)} rows -> {path}")


if __name__ == "__main__":
    apps = generate_apps()
    censored = sum(1 for r in apps if r["churned"] == 0)
    print(f"Censored (still active at end of window): {censored} ({censored/len(apps):.1%})")
    write_csv(
        apps,
        OUTPUT_DIR / "playstore_apps.csv",
        ["app_id", "category", "rating", "installs", "price", "content_rating",
         "days_since_update", "size_mb", "duration_months", "churned"],
    )
