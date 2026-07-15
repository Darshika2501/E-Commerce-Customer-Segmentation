"""
E-Commerce Customer Segmentation
Analyzes customer spending patterns using RFM analysis + K-Means clustering
"""

import sqlite3
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from datetime import datetime, timedelta
import warnings
import os

warnings.filterwarnings('ignore')

# ─────────────────────────────────────────────────────────────
# 1. DATABASE SETUP & SYNTHETIC DATA GENERATION
# ─────────────────────────────────────────────────────────────

def create_database(db_path="ecommerce.db"):
    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()

    cursor.executescript("""
        DROP TABLE IF EXISTS orders;
        DROP TABLE IF EXISTS customers;
        DROP TABLE IF EXISTS products;

        CREATE TABLE customers (
            customer_id   INTEGER PRIMARY KEY,
            name          TEXT,
            email         TEXT,
            city          TEXT,
            signup_date   TEXT
        );

        CREATE TABLE products (
            product_id    INTEGER PRIMARY KEY,
            name          TEXT,
            category      TEXT,
            price         REAL
        );

        CREATE TABLE orders (
            order_id      INTEGER PRIMARY KEY,
            customer_id   INTEGER,
            product_id    INTEGER,
            quantity      INTEGER,
            order_date    TEXT,
            total_amount  REAL,
            FOREIGN KEY (customer_id) REFERENCES customers(customer_id),
            FOREIGN KEY (product_id)  REFERENCES products(product_id)
        );
    """)

    # ── Synthetic customers ──────────────────────────────────
    np.random.seed(42)
    cities = ["Mumbai", "Delhi", "Bengaluru", "Hyderabad", "Chennai",
              "Pune", "Kolkata", "Ahmedabad", "Jaipur", "Lucknow"]
    first = ["Aarav","Vivaan","Aditya","Meera","Priya","Rohan","Sneha",
             "Arjun","Neha","Karan","Divya","Raj","Pooja","Amit","Sunita"]
    last  = ["Sharma","Patel","Gupta","Kumar","Singh","Verma","Joshi",
             "Mehta","Nair","Reddy","Iyer","Chopra","Bose","Das","Rao"]

    n_customers = 500
    customers = []
    base_date = datetime(2022, 1, 1)
    for i in range(1, n_customers + 1):
        signup = base_date + timedelta(days=int(np.random.randint(0, 365)))
        customers.append((
            i,
            f"{np.random.choice(first)} {np.random.choice(last)}",
            f"user{i}@email.com",
            np.random.choice(cities),
            signup.strftime("%Y-%m-%d")
        ))
    cursor.executemany(
        "INSERT INTO customers VALUES (?,?,?,?,?)", customers)

    # ── Synthetic products ───────────────────────────────────
    products = [
        (1,"iPhone 14","Electronics",79999),
        (2,"Samsung TV 55\"","Electronics",54999),
        (3,"Sony Headphones","Electronics",12999),
        (4,"Levi's Jeans","Fashion",3499),
        (5,"Nike Shoes","Fashion",6999),
        (6,"Cotton Kurta","Fashion",1299),
        (7,"Rice 10kg","Groceries",599),
        (8,"Cooking Oil 5L","Groceries",799),
        (9,"Basmati Rice 5kg","Groceries",449),
        (10,"Yoga Mat","Sports",1999),
        (11,"Dumbbell Set","Sports",4599),
        (12,"Cricket Bat","Sports",2299),
        (13,"Python Book","Books",799),
        (14,"Fiction Novel","Books",399),
        (15,"Business Guide","Books",599),
    ]
    cursor.executemany("INSERT INTO products VALUES (?,?,?,?)", products)

    # ── Synthetic orders ─────────────────────────────────────
    # Assign realistic spending profiles
    profiles = np.random.choice(
        ["whale","loyal","occasional","lapsed","new"],
        size=n_customers,
        p=[0.05, 0.20, 0.40, 0.25, 0.10]
    )

    order_id = 1
    orders   = []
    end_date = datetime(2024, 12, 31)
    analysis_date = datetime(2025, 1, 1)

    profile_params = {
        "whale":      dict(n=(30,60), recency=(1,30),  spend=(5000,80000)),
        "loyal":      dict(n=(15,30), recency=(1,60),  spend=(1000,15000)),
        "occasional": dict(n=(4,14),  recency=(30,180),spend=(500,5000)),
        "lapsed":     dict(n=(1,5),   recency=(180,365),spend=(300,3000)),
        "new":        dict(n=(1,3),   recency=(1,60),  spend=(200,2000)),
    }

    for cid, profile in enumerate(profiles, start=1):
        p   = profile_params[profile]
        n_o = np.random.randint(*p["n"])
        # most recent purchase within recency window
        last_purchase = analysis_date - timedelta(
            days=int(np.random.randint(*p["recency"])))
        for _ in range(n_o):
            order_date = last_purchase - timedelta(
                days=int(np.random.randint(0, 365)))
            if order_date < datetime(2022, 1, 1):
                order_date = datetime(2022, 1, 1) + timedelta(
                    days=int(np.random.randint(0, 30)))
            pid    = int(np.random.randint(1, 16))
            qty    = int(np.random.randint(1, 4))
            amount = round(float(np.random.uniform(*p["spend"])), 2)
            orders.append((
                order_id, cid, pid, qty,
                order_date.strftime("%Y-%m-%d"), amount
            ))
            order_id += 1

    cursor.executemany(
        "INSERT INTO orders VALUES (?,?,?,?,?,?)", orders)

    conn.commit()
    print(f"✅ Database created → {db_path}")
    print(f"   Customers : {n_customers:,}")
    print(f"   Orders    : {len(orders):,}")
    return conn, analysis_date


# ─────────────────────────────────────────────────────────────
# 2. SQL — RFM FEATURE EXTRACTION
# ─────────────────────────────────────────────────────────────

RFM_SQL = """
SELECT
    c.customer_id,
    c.name,
    c.city,
    -- Recency: days since last purchase
    JULIANDAY(:analysis_date) - JULIANDAY(MAX(o.order_date)) AS recency_days,
    -- Frequency: number of orders
    COUNT(DISTINCT o.order_id)                                AS frequency,
    -- Monetary: total spend
    ROUND(SUM(o.total_amount), 2)                            AS monetary,
    -- Avg order value
    ROUND(AVG(o.total_amount), 2)                            AS avg_order_value,
    -- Most recent order date
    MAX(o.order_date)                                        AS last_purchase
FROM customers c
JOIN orders o ON c.customer_id = o.customer_id
GROUP BY c.customer_id, c.name, c.city
"""

CATEGORY_SQL = """
SELECT
    o.customer_id,
    p.category,
    COUNT(*)          AS purchases,
    SUM(o.total_amount) AS spend
FROM orders o
JOIN products p ON o.product_id = p.product_id
GROUP BY o.customer_id, p.category
"""


def extract_rfm(conn, analysis_date):
    rfm = pd.read_sql_query(
        RFM_SQL, conn,
        params={"analysis_date": analysis_date.strftime("%Y-%m-%d")}
    )
    cat = pd.read_sql_query(CATEGORY_SQL, conn)
    # Pivot favourite category per customer
    fav = (cat.sort_values("spend", ascending=False)
               .drop_duplicates("customer_id")[["customer_id","category"]]
               .rename(columns={"category":"fav_category"}))
    rfm = rfm.merge(fav, on="customer_id", how="left")
    print(f"\n📊 RFM table shape: {rfm.shape}")
    print(rfm[["recency_days","frequency","monetary"]].describe().round(1))
    return rfm


# ─────────────────────────────────────────────────────────────
# 3. CLUSTERING — K-MEANS ON RFM SCORES
# ─────────────────────────────────────────────────────────────

def compute_rfm_scores(rfm):
    """Rank customers 1-5 on each RFM dimension."""
    df = rfm.copy()
    df["R"] = pd.qcut(df["recency_days"], 5, labels=[5,4,3,2,1])
    df["F"] = pd.qcut(df["frequency"].rank(method="first"), 5, labels=[1,2,3,4,5])
    df["M"] = pd.qcut(df["monetary"],   5, labels=[1,2,3,4,5])
    df[["R","F","M"]] = df[["R","F","M"]].astype(int)
    df["rfm_score"] = df["R"] + df["F"] + df["M"]
    return df


def find_optimal_k(X_scaled, k_range=range(2,9)):
    """Elbow + silhouette to pick best k."""
    inertias, silhouettes = [], []
    for k in k_range:
        km = KMeans(n_clusters=k, random_state=42, n_init=10)
        km.fit(X_scaled)
        inertias.append(km.inertia_)
        silhouettes.append(silhouette_score(X_scaled, km.labels_))
    best_k = list(k_range)[np.argmax(silhouettes)]
    print(f"\n🔍 Optimal k = {best_k}  (silhouette={max(silhouettes):.3f})")
    return best_k, inertias, silhouettes


def cluster_customers(rfm_scored):
    features = ["recency_days","frequency","monetary","avg_order_value"]
    X = rfm_scored[features].values
    scaler  = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    best_k, inertias, silhouettes = find_optimal_k(X_scaled)
    km = KMeans(n_clusters=best_k, random_state=42, n_init=10)
    rfm_scored["cluster"] = km.fit_predict(X_scaled)

    # ── Label clusters by mean RFM score ────────────────────
    cluster_stats = (rfm_scored.groupby("cluster")
                     [["recency_days","frequency","monetary","rfm_score"]]
                     .mean())
    # Sort: high monetary + high frequency + low recency = champion
    cluster_stats["rank"] = (
        -cluster_stats["monetary"]
        - cluster_stats["frequency"] * 1000
        + cluster_stats["recency_days"] * 10
    ).rank().astype(int)

    labels_map = {
        1: "🏆 Champions",
        2: "💎 High-Value",
        3: "🔄 Loyal",
        4: "⏳ At Risk",
        5: "😴 Inactive",
        6: "🌱 New",
        7: "🎯 Potential",
    }
    rank_to_label = {r: labels_map.get(r, f"Segment {r}")
                     for r in cluster_stats["rank"]}
    cluster_to_label = {c: rank_to_label[row["rank"]]
                        for c, row in cluster_stats.iterrows()}
    rfm_scored["segment"] = rfm_scored["cluster"].map(cluster_to_label)

    return rfm_scored, cluster_stats, inertias, silhouettes


# ─────────────────────────────────────────────────────────────
# 4. VISUALISATIONS
# ─────────────────────────────────────────────────────────────

PALETTE = {
    "bg":      "#0F1117",
    "panel":   "#1A1D2E",
    "accent1": "#6C63FF",
    "accent2": "#FF6584",
    "accent3": "#43D9AD",
    "accent4": "#FFB347",
    "text":    "#E8EAED",
    "subtext": "#9AA0B0",
}

SEG_COLORS = [
    "#6C63FF","#43D9AD","#FFB347",
    "#FF6584","#56CCF2","#F2994A","#BB6BD9"
]

def style_ax(ax, title=""):
    ax.set_facecolor(PALETTE["panel"])
    ax.tick_params(colors=PALETTE["subtext"], labelsize=9)
    for spine in ax.spines.values():
        spine.set_edgecolor("#2D3148")
    ax.title.set_color(PALETTE["text"])
    ax.xaxis.label.set_color(PALETTE["subtext"])
    ax.yaxis.label.set_color(PALETTE["subtext"])
    if title:
        ax.set_title(title, fontsize=11, fontweight="bold", pad=10)


def make_dashboard(rfm_scored, inertias, silhouettes, out_dir="charts"):
    os.makedirs(out_dir, exist_ok=True)
    seg_counts  = rfm_scored["segment"].value_counts()
    seg_revenue = rfm_scored.groupby("segment")["monetary"].sum().sort_values(ascending=False)
    segments    = seg_counts.index.tolist()
    colors      = SEG_COLORS[:len(segments)]

    plt.rcParams.update({
        "figure.facecolor": PALETTE["bg"],
        "text.color":       PALETTE["text"],
        "font.family":      "DejaVu Sans",
    })

    # ── Chart 1: Segment Distribution ───────────────────────
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.patch.set_facecolor(PALETTE["bg"])
    fig.suptitle("Customer Segment Distribution", fontsize=14,
                 color=PALETTE["text"], fontweight="bold", y=1.02)

    ax = axes[0]
    bars = ax.barh(seg_counts.index, seg_counts.values, color=colors, height=0.6)
    for bar, val in zip(bars, seg_counts.values):
        ax.text(bar.get_width() + 2, bar.get_y() + bar.get_height()/2,
                f"{val}", va="center", color=PALETTE["text"], fontsize=9)
    style_ax(ax, "Customers per Segment")
    ax.invert_yaxis()
    ax.grid(axis="x", alpha=0.15, color=PALETTE["subtext"])

    ax = axes[1]
    wedges, texts, autotexts = ax.pie(
        seg_counts.values, labels=seg_counts.index,
        colors=colors, autopct="%1.1f%%",
        pctdistance=0.75, startangle=140,
        wedgeprops=dict(width=0.6, edgecolor=PALETTE["bg"], linewidth=2)
    )
    for t in texts:    t.set_color(PALETTE["text"]); t.set_fontsize(8)
    for t in autotexts: t.set_color(PALETTE["bg"]); t.set_fontsize(7)
    ax.set_facecolor(PALETTE["panel"])
    ax.set_title("Share of Customers", color=PALETTE["text"],
                 fontsize=11, fontweight="bold")

    plt.tight_layout()
    plt.savefig(f"{out_dir}/1_segment_distribution.png",
                dpi=150, bbox_inches="tight", facecolor=PALETTE["bg"])
    plt.close()

    # ── Chart 2: Revenue by Segment ──────────────────────────
    fig, ax = plt.subplots(figsize=(12, 5))
    fig.patch.set_facecolor(PALETTE["bg"])
    seg_order = seg_revenue.index.tolist()
    bar_colors = [SEG_COLORS[segments.index(s) % len(SEG_COLORS)] for s in seg_order]
    bars = ax.bar(range(len(seg_order)), seg_revenue.values,
                  color=bar_colors, width=0.6, edgecolor=PALETTE["bg"], linewidth=1.5)
    ax.set_xticks(range(len(seg_order)))
    ax.set_xticklabels(seg_order, rotation=20, ha="right", fontsize=9)
    for bar, val in zip(bars, seg_revenue.values):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + seg_revenue.max()*0.01,
                f"₹{val/1e6:.1f}M", ha="center", va="bottom",
                color=PALETTE["text"], fontsize=9, fontweight="bold")
    ax.yaxis.set_major_formatter(
        matplotlib.ticker.FuncFormatter(lambda x, _: f"₹{x/1e6:.1f}M"))
    style_ax(ax, "Total Revenue by Customer Segment")
    ax.grid(axis="y", alpha=0.15, color=PALETTE["subtext"])
    plt.tight_layout()
    plt.savefig(f"{out_dir}/2_revenue_by_segment.png",
                dpi=150, bbox_inches="tight", facecolor=PALETTE["bg"])
    plt.close()

    # ── Chart 3: RFM Scatter ─────────────────────────────────
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.patch.set_facecolor(PALETTE["bg"])
    fig.suptitle("RFM Behaviour Map", fontsize=14,
                 color=PALETTE["text"], fontweight="bold")

    ax = axes[0]
    for i, seg in enumerate(segments):
        mask = rfm_scored["segment"] == seg
        ax.scatter(
            rfm_scored.loc[mask,"recency_days"],
            rfm_scored.loc[mask,"frequency"],
            c=SEG_COLORS[i % len(SEG_COLORS)], alpha=0.65,
            s=rfm_scored.loc[mask,"monetary"]/rfm_scored["monetary"].max()*120+10,
            label=seg, edgecolors="none"
        )
    ax.set_xlabel("Recency (days since last order)")
    ax.set_ylabel("Frequency (orders)")
    legend = ax.legend(fontsize=7, framealpha=0.2,
                       facecolor=PALETTE["panel"], labelcolor=PALETTE["text"])
    style_ax(ax, "Recency vs Frequency  (size = spend)")
    ax.grid(alpha=0.1, color=PALETTE["subtext"])

    ax = axes[1]
    for i, seg in enumerate(segments):
        mask = rfm_scored["segment"] == seg
        ax.scatter(
            rfm_scored.loc[mask,"frequency"],
            rfm_scored.loc[mask,"monetary"],
            c=SEG_COLORS[i % len(SEG_COLORS)], alpha=0.65,
            s=40, label=seg, edgecolors="none"
        )
    ax.set_xlabel("Frequency (orders)")
    ax.set_ylabel("Monetary (₹)")
    ax.yaxis.set_major_formatter(
        matplotlib.ticker.FuncFormatter(lambda x, _: f"₹{x/1e3:.0f}K"))
    ax.legend(fontsize=7, framealpha=0.2,
              facecolor=PALETTE["panel"], labelcolor=PALETTE["text"])
    style_ax(ax, "Frequency vs Monetary")
    ax.grid(alpha=0.1, color=PALETTE["subtext"])

    plt.tight_layout()
    plt.savefig(f"{out_dir}/3_rfm_scatter.png",
                dpi=150, bbox_inches="tight", facecolor=PALETTE["bg"])
    plt.close()

    # ── Chart 4: Elbow + Silhouette ──────────────────────────
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    fig.patch.set_facecolor(PALETTE["bg"])
    k_range = list(range(2, 2 + len(inertias)))

    axes[0].plot(k_range, inertias, "o-", color=PALETTE["accent1"], lw=2, ms=7)
    axes[0].fill_between(k_range, inertias, alpha=0.15, color=PALETTE["accent1"])
    style_ax(axes[0], "Elbow Method (Inertia)")
    axes[0].set_xlabel("Number of Clusters k")
    axes[0].set_ylabel("Inertia")
    axes[0].grid(alpha=0.15, color=PALETTE["subtext"])

    axes[1].plot(k_range, silhouettes, "o-", color=PALETTE["accent3"], lw=2, ms=7)
    best_idx = np.argmax(silhouettes)
    axes[1].axvline(k_range[best_idx], color=PALETTE["accent2"],
                    linestyle="--", alpha=0.7, label=f"Best k={k_range[best_idx]}")
    style_ax(axes[1], "Silhouette Score")
    axes[1].set_xlabel("Number of Clusters k")
    axes[1].set_ylabel("Silhouette Score")
    axes[1].legend(fontsize=9, framealpha=0.2,
                   facecolor=PALETTE["panel"], labelcolor=PALETTE["text"])
    axes[1].grid(alpha=0.15, color=PALETTE["subtext"])

    plt.tight_layout()
    plt.savefig(f"{out_dir}/4_optimal_k.png",
                dpi=150, bbox_inches="tight", facecolor=PALETTE["bg"])
    plt.close()

    # ── Chart 5: Segment Heatmap ─────────────────────────────
    seg_profile = rfm_scored.groupby("segment")[
        ["recency_days","frequency","monetary","avg_order_value","rfm_score"]
    ].mean().round(1)
    seg_profile.columns = ["Recency↓","Frequency↑","Revenue↑","Avg Order↑","RFM Score↑"]

    fig, ax = plt.subplots(figsize=(11, max(4, len(seg_profile)*0.7+1.5)))
    fig.patch.set_facecolor(PALETTE["bg"])

    normed = seg_profile.copy()
    for col in normed.columns:
        rng = normed[col].max() - normed[col].min()
        if rng == 0: normed[col] = 0.5
        elif "↓" in col:  normed[col] = 1 - (normed[col] - normed[col].min()) / rng
        else:             normed[col] = (normed[col] - normed[col].min()) / rng

    sns.heatmap(normed, annot=seg_profile, fmt=".0f",
                cmap="RdYlGn", ax=ax, linewidths=0.5,
                linecolor=PALETTE["bg"],
                cbar_kws={"label":"Normalized score"},
                annot_kws={"size":9})
    ax.set_facecolor(PALETTE["panel"])
    ax.set_title("Segment Profile Heatmap", color=PALETTE["text"],
                 fontsize=12, fontweight="bold", pad=12)
    ax.tick_params(colors=PALETTE["text"], labelsize=9)
    ax.set_xlabel("Metrics  (↑ higher is better  /  ↓ lower is better)",
                  color=PALETTE["subtext"], fontsize=9)
    plt.tight_layout()
    plt.savefig(f"{out_dir}/5_segment_heatmap.png",
                dpi=150, bbox_inches="tight", facecolor=PALETTE["bg"])
    plt.close()

    # ── Chart 6: Favourite category breakdown ────────────────
    cat_seg = rfm_scored.groupby(["segment","fav_category"]).size().unstack(fill_value=0)
    fig, ax = plt.subplots(figsize=(13, 5))
    fig.patch.set_facecolor(PALETTE["bg"])
    cat_seg.plot(kind="bar", ax=ax, colormap="tab10", width=0.7,
                 edgecolor=PALETTE["bg"])
    style_ax(ax, "Favourite Category by Segment")
    ax.set_xlabel("")
    ax.set_ylabel("Customers")
    ax.set_xticklabels(ax.get_xticklabels(), rotation=20, ha="right")
    ax.legend(title="Category", fontsize=8, title_fontsize=9,
              framealpha=0.2, facecolor=PALETTE["panel"],
              labelcolor=PALETTE["text"])
    ax.grid(axis="y", alpha=0.15, color=PALETTE["subtext"])
    plt.tight_layout()
    plt.savefig(f"{out_dir}/6_category_by_segment.png",
                dpi=150, bbox_inches="tight", facecolor=PALETTE["bg"])
    plt.close()

    print(f"\n📈 Charts saved to '{out_dir}/'")
    return out_dir


# ─────────────────────────────────────────────────────────────
# 5. BUSINESS INSIGHTS REPORT (SQL + Pandas)
# ─────────────────────────────────────────────────────────────

def print_insights(rfm_scored, conn):
    print("\n" + "═"*60)
    print("  CUSTOMER SEGMENTATION — BUSINESS INSIGHTS")
    print("═"*60)

    seg_stats = (rfm_scored.groupby("segment")
                 .agg(
                     customers=("customer_id","count"),
                     avg_recency=("recency_days","mean"),
                     avg_frequency=("frequency","mean"),
                     total_revenue=("monetary","sum"),
                     avg_revenue=("monetary","mean"),
                     avg_rfm=("rfm_score","mean"),
                 )
                 .sort_values("avg_rfm", ascending=False)
                 .round(1))

    total_rev = rfm_scored["monetary"].sum()
    seg_stats["revenue_%"] = (seg_stats["total_revenue"] / total_rev * 100).round(1)

    print(f"\n{'Segment':<20} {'Customers':>9} {'Avg Recency':>11} "
          f"{'Avg Orders':>10} {'Total Rev':>12} {'Rev %':>7}")
    print("─"*75)
    for seg, row in seg_stats.iterrows():
        print(f"{seg:<20} {row['customers']:>9,} {row['avg_recency']:>10.0f}d "
              f"{row['avg_frequency']:>10.1f} "
              f"₹{row['total_revenue']:>10,.0f} {row['revenue_%']:>6.1f}%")

    print(f"\n{'─'*75}")
    print(f"{'TOTAL':<20} {rfm_scored.shape[0]:>9,} {'':>22} ₹{total_rev:>10,.0f} {'100.0':>6}%")

    # Top-10 high-value customers
    top10 = (rfm_scored.nlargest(10, "monetary")
             [["name","city","frequency","monetary","segment"]]
             .reset_index(drop=True))
    print("\n\n🏆 TOP 10 HIGH-VALUE CUSTOMERS")
    print("─"*60)
    for _, r in top10.iterrows():
        print(f"  {r['name']:<28} {r['city']:<14} "
              f"₹{r['monetary']:>10,.0f}  {r['segment']}")

    # Frequent buyers (top decile by orders)
    freq_threshold = rfm_scored["frequency"].quantile(0.9)
    freq_buyers = rfm_scored[rfm_scored["frequency"] >= freq_threshold]
    print(f"\n\n🔄 FREQUENT BUYERS  (≥{freq_threshold:.0f} orders)")
    print(f"   {len(freq_buyers):,} customers  |  "
          f"avg spend ₹{freq_buyers['monetary'].mean():,.0f}  |  "
          f"top segment: {freq_buyers['segment'].value_counts().idxmax()}")

    # Quick SQL sanity-check
    monthly = pd.read_sql_query("""
        SELECT SUBSTR(order_date,1,7) AS month,
               COUNT(*)               AS orders,
               ROUND(SUM(total_amount),0) AS revenue
        FROM orders
        GROUP BY month
        ORDER BY month
    """, conn)
    print(f"\n\n📅 MONTHLY TREND (last 6 months)")
    print(f"   {'Month':<10} {'Orders':>7} {'Revenue':>12}")
    print("   " + "─"*32)
    for _, r in monthly.tail(6).iterrows():
        print(f"   {r['month']:<10} {int(r['orders']):>7,} ₹{int(r['revenue']):>10,}")

    print("\n\n💡 RECOMMENDED ACTIONS")
    print("─"*60)
    actions = {
        "Champions / High-Value": "Reward with loyalty programme; upsell premium SKUs.",
        "Loyal":                  "Cross-sell complementary categories.",
        "At Risk":                "Send personalised win-back campaign within 7 days.",
        "Inactive / Lapsed":      "Reactivate via discount offer; if no response, sunset.",
        "New / Potential":        "Onboard journey: 2nd purchase incentive within 30 days.",
    }
    for segment, action in actions.items():
        print(f"  • {segment:<25} → {action}")
    print()


# ─────────────────────────────────────────────────────────────
# 6. EXPORT RESULTS
# ─────────────────────────────────────────────────────────────

def export_results(rfm_scored, out_dir="charts"):
    csv_path = f"{out_dir}/customer_segments.csv"
    rfm_scored[[
        "customer_id","name","city","recency_days","frequency",
        "monetary","avg_order_value","R","F","M","rfm_score",
        "fav_category","segment"
    ]].to_csv(csv_path, index=False)
    print(f"💾 Segmented customer data → {csv_path}")
    return csv_path


# ─────────────────────────────────────────────────────────────
# 7. ENTRY POINT
# ─────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("="*60)
    print("  E-COMMERCE CUSTOMER SEGMENTATION")
    print("  Python + SQL + K-Means RFM Analysis")
    print("="*60)

    conn, analysis_date = create_database("ecommerce.db")
    rfm                 = extract_rfm(conn, analysis_date)
    rfm_scored          = compute_rfm_scores(rfm)
    rfm_scored, cluster_stats, inertias, silhouettes = cluster_customers(rfm_scored)

    print_insights(rfm_scored, conn)
    make_dashboard(rfm_scored, inertias, silhouettes)
    export_results(rfm_scored)

    conn.close()
    print("\n✅ Analysis complete!")
