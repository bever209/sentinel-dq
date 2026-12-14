"""A campus-marketplace dataset (modeled on a student trading app) with planted issues.

Three tables: users, listings, orders. Known issues are planted at random rows and
recorded in a ground-truth table (`_truth`), so we can measure exactly which issues
a rule set catches. Issues come in two kinds:

  profile-level   visible from one column's statistics (nulls, duplicates, ranges, formats)
  business-logic  only visible by relating columns or tables (totals, time order, self-trades)
  semantic        conditional rules that depend on what a value means (status vs other fields)

Constraint discovery handles the first two kinds; the third is what the Gemini agents are for.
"""

from __future__ import annotations

import datetime as dt

import duckdb
import numpy as np
import pandas as pd

CATEGORIES = ["textbooks", "electronics", "furniture", "clothing", "tickets", "dorm", "bikes"]
SCHOOLS = ["Columbia", "Barnard", "Teachers College"]
STATUSES = ["completed", "shipped", "pending", "cancelled", "refunded"]

ISSUES = {
    # name: (table, kind, description)
    "missing_email": ("users", "profile", "user email is NULL"),
    "invalid_email": ("users", "profile", "email is not a valid address"),
    "duplicate_order": ("orders", "profile", "order_id appears twice"),
    "negative_price": ("listings", "profile", "listing price is negative"),
    "orphan_buyer": ("orders", "profile", "buyer_id does not exist in users"),
    "invalid_status": ("orders", "profile", "order status outside the allowed set"),
    "future_order": ("orders", "profile", "ordered_at is in the future"),
    "total_mismatch": ("orders", "business", "total != quantity * unit_price"),
    "shipped_before_ordered": ("orders", "business", "shipped_at earlier than ordered_at"),
    "refund_exceeds_total": ("orders", "business", "refund_amount larger than total"),
    "self_purchase": ("orders", "business", "buyer_id equals seller_id"),
    "seller_mismatch": ("orders", "business", "order seller_id differs from the listing's seller"),
    "order_before_listing": ("orders", "business", "order placed before the listing was created"),
    "order_before_signup": ("orders", "business", "buyer ordered before creating an account"),
    # conditional rules that depend on what a status MEANS: beyond pattern-based discovery
    "cancelled_but_shipped": ("orders", "semantic", "a cancelled order has a ship date"),
    "refund_without_refund_status": ("orders", "semantic", "money refunded on an order not marked refunded"),
    "completed_without_shipping": ("orders", "semantic", "a completed order was never shipped"),
}

PK = {"users": "user_id", "listings": "listing_id", "orders": "order_id"}

# Extra issue types for the extended demo (generate(..., extended=True)), aimed at the newer heuristics.
ISSUES_EXT = {
    "phone_bad_format": ("users", "profile", "phone not in the 999-999-9999 format"),
    "phone_placeholder": ("users", "profile", "phone is a placeholder like N/A"),
    "duplicate_email": ("users", "profile", "two accounts share an email"),
    "age_out_of_range": ("users", "profile", "age above 130"),
    "name_stray_spaces": ("users", "profile", "display name with leading/trailing spaces"),
    "placeholder_date": ("listings", "profile", "listing created_at is a placeholder date (1970-01-01)"),
    "placeholder_price": ("listings", "profile", "listing price is a placeholder (9999)"),
    "tiny_price": ("listings", "profile", "listing price implausibly low (0.01)"),
    "duplicate_listing": ("listings", "profile", "a listing entered twice under a new id"),
    "fractional_quantity": ("orders", "profile", "order quantity is not a whole number"),
}
ALL_ISSUES = {**ISSUES, **ISSUES_EXT}


def generate(n_users: int = 800, n_listings: int = 1500, n_orders: int = 3000,
             per_issue: int = 12, seed: int = 11, today: dt.datetime | None = None, extended: bool = False):
    rng = np.random.default_rng(seed)
    today = today or dt.datetime(2026, 5, 1)
    start = today - dt.timedelta(days=365)

    def rand_time(lo: dt.datetime, hi: dt.datetime) -> dt.datetime:
        return lo + dt.timedelta(seconds=float(rng.uniform(0, (hi - lo).total_seconds())))

    users = pd.DataFrame({
        "user_id": np.arange(1, n_users + 1),
        "email": [f"student{i}@columbia.edu" if rng.random() < 0.8 else f"uni{i}@barnard.edu" for i in range(1, n_users + 1)],
        "school": rng.choice(SCHOOLS, n_users, p=[0.7, 0.2, 0.1]),
        "is_verified": rng.random(n_users) < 0.85,
        "created_at": [rand_time(start - dt.timedelta(days=200), today - dt.timedelta(days=30)) for _ in range(n_users)],
    })

    sellers = rng.choice(users["user_id"], n_listings)
    listings = pd.DataFrame({
        "listing_id": np.arange(1, n_listings + 1),
        "seller_id": sellers,
        "category": rng.choice(CATEGORIES, n_listings),
        "price": np.round(rng.lognormal(3.3, 0.8, n_listings), 2),
        "condition": rng.choice(["new", "like new", "good", "fair"], n_listings),
        "created_at": [rand_time(max(start, users.loc[s - 1, "created_at"]), today - dt.timedelta(days=10)) for s in sellers],
    })

    rows = []
    for oid in range(1, n_orders + 1):
        lst = listings.iloc[int(rng.integers(n_listings))]
        buyer = int(rng.integers(1, n_users + 1))
        while buyer == lst.seller_id:
            buyer = int(rng.integers(1, n_users + 1))
        lo = max(lst.created_at, users.loc[buyer - 1, "created_at"])
        ordered = rand_time(lo, today - dt.timedelta(days=1))
        qty = int(rng.choice([1, 1, 1, 1, 2, 3]))
        status = rng.choice(STATUSES, p=[0.6, 0.15, 0.1, 0.1, 0.05])
        shipped = ordered + dt.timedelta(hours=float(rng.uniform(2, 96))) if status in ("completed", "shipped", "refunded") else None
        if shipped is not None and shipped > today:  # not shipped yet
            shipped, status = None, "pending"
        total = round(qty * lst.price, 2)
        refund = round(total * rng.uniform(0.3, 1.0), 2) if status == "refunded" else 0.0
        rows.append(dict(order_id=oid, listing_id=int(lst.listing_id), buyer_id=buyer, seller_id=int(lst.seller_id),
                         quantity=qty, unit_price=float(lst.price), total=total, status=status,
                         ordered_at=ordered, shipped_at=shipped, refund_amount=refund))
    orders = pd.DataFrame(rows)

    truth = []
    used: dict[str, set] = {"users": set(), "listings": set(), "orders": set()}

    def pick(table: str, df: pd.DataFrame, cond=None) -> int:
        """A random row index not already corrupted (optionally satisfying cond)."""
        pool = df.index if cond is None else df.index[cond(df)]
        if not any(df.loc[j, PK[table]] not in used[table] for j in pool):
            raise ValueError(f"not enough eligible {table} rows to plant this many issues; lower per_issue")
        while True:
            i = int(rng.choice(pool))
            if df.loc[i, PK[table]] not in used[table]:
                used[table].add(df.loc[i, PK[table]])
                return i

    for _ in range(per_issue):
        i = pick("users", users); users.loc[i, "email"] = None
        truth.append(("missing_email", "users", int(users.loc[i, "user_id"])))
        i = pick("users", users); users.loc[i, "email"] = rng.choice(["n/a", "student at columbia", "abc@", "@columbia.edu"])
        truth.append(("invalid_email", "users", int(users.loc[i, "user_id"])))
        i = pick("listings", listings); listings.loc[i, "price"] = -abs(listings.loc[i, "price"])
        truth.append(("negative_price", "listings", int(listings.loc[i, "listing_id"])))

        i = pick("orders", orders); orders.loc[i, "buyer_id"] = 90000 + i
        truth.append(("orphan_buyer", "orders", int(orders.loc[i, "order_id"])))
        i = pick("orders", orders); orders.loc[i, "status"] = rng.choice(["COMPLETE", "done", "unknown"])
        truth.append(("invalid_status", "orders", int(orders.loc[i, "order_id"])))
        i = pick("orders", orders, lambda d: d.shipped_at.isna())
        orders.loc[i, "ordered_at"] = today + dt.timedelta(days=int(rng.integers(30, 400)))
        truth.append(("future_order", "orders", int(orders.loc[i, "order_id"])))
        i = pick("orders", orders); orders.loc[i, "total"] = round(orders.loc[i, "total"] * rng.choice([0.5, 1.5, 10]), 2)
        truth.append(("total_mismatch", "orders", int(orders.loc[i, "order_id"])))
        i = pick("orders", orders, lambda d: d.shipped_at.notna())
        orders.loc[i, "shipped_at"] = orders.loc[i, "ordered_at"] - dt.timedelta(days=int(rng.integers(1, 20)))
        truth.append(("shipped_before_ordered", "orders", int(orders.loc[i, "order_id"])))
        i = pick("orders", orders, lambda d: d.status == "refunded")
        orders.loc[i, "refund_amount"] = round(orders.loc[i, "total"] * rng.uniform(1.2, 3), 2)
        truth.append(("refund_exceeds_total", "orders", int(orders.loc[i, "order_id"])))
        i = pick("orders", orders); orders.loc[i, "buyer_id"] = orders.loc[i, "seller_id"]
        truth.append(("self_purchase", "orders", int(orders.loc[i, "order_id"])))
        i = pick("orders", orders)
        other = int(rng.integers(1, n_users + 1))
        while other in (orders.loc[i, "seller_id"], orders.loc[i, "buyer_id"]):
            other = int(rng.integers(1, n_users + 1))
        orders.loc[i, "seller_id"] = other
        truth.append(("seller_mismatch", "orders", int(orders.loc[i, "order_id"])))
        i = pick("orders", orders, lambda d: d.shipped_at.isna())
        created = listings.set_index("listing_id").loc[orders.loc[i, "listing_id"], "created_at"]
        orders.loc[i, "ordered_at"] = created - dt.timedelta(days=int(rng.integers(2, 30)))
        truth.append(("order_before_listing", "orders", int(orders.loc[i, "order_id"])))
        lcreated_map = listings.set_index("listing_id")["created_at"]
        signup_map = users.set_index("user_id")["created_at"]
        eligible = lambda d: (d.shipped_at.isna()
                              & (d.listing_id.map(lcreated_map) < d.buyer_id.map(signup_map) - dt.timedelta(days=2)))
        i = pick("orders", orders, eligible)
        signup = signup_map[orders.loc[i, "buyer_id"]]
        lcreated = lcreated_map[orders.loc[i, "listing_id"]]
        orders.loc[i, "ordered_at"] = lcreated + (signup - lcreated) / 2
        truth.append(("order_before_signup", "orders", int(orders.loc[i, "order_id"])))

        i = pick("orders", orders, lambda d: (d.status == "cancelled") & (d.ordered_at < today - dt.timedelta(days=3)))
        orders.loc[i, "shipped_at"] = orders.loc[i, "ordered_at"] + dt.timedelta(hours=float(rng.uniform(5, 48)))
        truth.append(("cancelled_but_shipped", "orders", int(orders.loc[i, "order_id"])))
        i = pick("orders", orders, lambda d: d.status == "completed")
        orders.loc[i, "refund_amount"] = round(orders.loc[i, "total"] * rng.uniform(0.2, 0.9), 2)
        truth.append(("refund_without_refund_status", "orders", int(orders.loc[i, "order_id"])))
        i = pick("orders", orders, lambda d: d.status == "completed")
        orders.loc[i, "shipped_at"] = None
        truth.append(("completed_without_shipping", "orders", int(orders.loc[i, "order_id"])))

    # duplicates last (they copy a clean row)
    for _ in range(per_issue):
        i = pick("orders", orders)
        orders = pd.concat([orders, orders.loc[[i]]], ignore_index=True)
        truth.append(("duplicate_order", "orders", int(orders.loc[i, "order_id"])))

    truth_df = pd.DataFrame(truth, columns=["issue", "table_name", "pk"])
    tables = {"users": users, "listings": listings, "orders": orders}
    if extended:
        tables, truth_df = _extend(tables, truth_df, per_issue, seed)
    return tables, truth_df


def _extend(tables: dict, truth: pd.DataFrame, per_issue: int, seed: int):
    """Add columns and plant the ISSUES_EXT issues, with a separate random stream so the base data is unchanged.

    New columns: users.phone (999-999-9999), users.display_name, users.age, users.dorm (legitimately empty for
    some Teachers College students: missing by design, not an error), and orders.quantity as a decimal type.
    """
    rng = np.random.default_rng(seed + 10_000)
    users, listings, orders = (tables[k].copy() for k in ("users", "listings", "orders"))
    nu = len(users)
    users["phone"] = [f"{rng.integers(200, 999)}-{rng.integers(200, 999)}-{rng.integers(0, 9999):04d}" for _ in range(nu)]
    first = ["Alex", "Sam", "Jordan", "Taylor", "Casey", "Riley", "Morgan", "Jamie", "Avery", "Quinn"]
    users["display_name"] = [f"{rng.choice(first)} {chr(65 + int(rng.integers(26)))}." for _ in range(nu)]
    users["age"] = rng.integers(18, 31, nu).astype(float)
    tc = users["school"].eq("Teachers College") & (rng.random(nu) < 0.6)
    users["dorm"] = np.where(tc, None, rng.choice(["John Jay", "Carman", "Wallach", "Hartley", "Furnald"], nu))
    orders["quantity"] = orders["quantity"].astype(float)

    taken = {t: set(truth.loc[truth.table_name == t, "pk"]) for t in ("users", "listings", "orders")}
    rows = []

    def pick(t: str, df: pd.DataFrame) -> int:
        while True:
            i = int(rng.integers(len(df)))
            k = df.loc[i, PK[t]]
            if k not in taken[t]:
                taken[t].add(k)
                return i

    for _ in range(per_issue):
        i = pick("users", users); users.loc[i, "phone"] = users.loc[i, "phone"].replace("-", "")
        rows.append(("phone_bad_format", "users", int(users.loc[i, "user_id"])))
        i = pick("users", users); users.loc[i, "phone"] = str(rng.choice(["N/A", "none", "-"]))
        rows.append(("phone_placeholder", "users", int(users.loc[i, "user_id"])))
        i = pick("users", users); j = pick("users", users)
        users.loc[i, "email"] = users.loc[j, "email"] if users.loc[j, "email"] else f"student{j + 1}@columbia.edu"
        rows.append(("duplicate_email", "users", int(users.loc[i, "user_id"])))
        rows.append(("duplicate_email", "users", int(users.loc[j, "user_id"])))  # both accounts share the email
        i = pick("users", users); users.loc[i, "age"] = float(rng.integers(150, 300))
        rows.append(("age_out_of_range", "users", int(users.loc[i, "user_id"])))
        i = pick("users", users); users.loc[i, "display_name"] = " " + users.loc[i, "display_name"] + " "
        rows.append(("name_stray_spaces", "users", int(users.loc[i, "user_id"])))
        i = pick("listings", listings); listings.loc[i, "created_at"] = dt.datetime(1970, 1, 1)
        rows.append(("placeholder_date", "listings", int(listings.loc[i, "listing_id"])))
        i = pick("listings", listings); listings.loc[i, "price"] = 9999.0
        rows.append(("placeholder_price", "listings", int(listings.loc[i, "listing_id"])))
        i = pick("listings", listings); listings.loc[i, "price"] = 0.01
        rows.append(("tiny_price", "listings", int(listings.loc[i, "listing_id"])))
        i = pick("orders", orders); orders.loc[i, "quantity"] = 2.5
        orders.loc[i, "total"] = round(2.5 * orders.loc[i, "unit_price"], 2)
        rows.append(("fractional_quantity", "orders", int(orders.loc[i, "order_id"])))
    for _ in range(per_issue):  # copies last, under new ids
        i = pick("listings", listings)
        new_id = int(listings["listing_id"].max()) + 1
        dup = listings.loc[[i]].copy(); dup["listing_id"] = new_id
        listings = pd.concat([listings, dup], ignore_index=True)
        taken["listings"].add(new_id)
        rows.append(("duplicate_listing", "listings", new_id))
    truth = pd.concat([truth, pd.DataFrame(rows, columns=truth.columns)], ignore_index=True)
    return {"users": users, "listings": listings, "orders": orders}, truth


def write(path: str, seed: int = 11, **kw) -> pd.DataFrame:
    tables, truth = generate(seed=seed, **kw)
    con = duckdb.connect(path)
    for name, df in tables.items():
        con.register("_df", df)
        con.execute(f"CREATE OR REPLACE TABLE {name} AS SELECT * FROM _df")
        con.unregister("_df")
    con.register("_t", truth)
    con.execute("CREATE OR REPLACE TABLE _truth AS SELECT * FROM _t")
    con.close()
    return truth
