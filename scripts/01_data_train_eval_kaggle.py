# =====================================================================
# DuckTalk v2 — ONE CELL: data → baselines (GPU 1) → fine-tune Qwen3-4B (GPU 0) → evaluate
# RUN THIS RIGHT AFTER "Restart & Clear Cell Outputs" (Run → Restart). Internet ON. GPU T4 x2.
# Changes vs v1:
#   • fresh model every run (refuses to run if torch is already loaded → no more stacked training)
#   • base model Qwen3-4B, 1 epoch, lr 1e-4, early stopping on a val set that can actually detect overfitting
#   • val = 2 held-out question types + general SQL (not the same templates as train)
#   • ~1,200 DuckDB-checked general SQL pairs (Spider/WikiSQL via sql-create-context) mixed in
#   • 3–4 extra phrasings per template + Roman-Urdu spelling variants (me/mein/main, kitni/ktni, ...)
#   • 38 hand-written test questions instead of 9
#   • test_unseen_db / test_unseen_template are regenerated identically, so numbers stay comparable
# =====================================================================
import sys, os
if "torch" in sys.modules:
    raise RuntimeError("torch is already imported in this kernel. Do Run → Restart, then run ONLY this cell.")
os.environ["CUDA_VISIBLE_DEVICES"] = "0"          # training GPU; baselines use GPU 1 via subprocess
import importlib.util, subprocess
if importlib.util.find_spec("unsloth") is None:
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-U", "unsloth"], check=False)

BASE = "Qwen/Qwen3-4B"
RUN  = "ft_4b_v2"
MAX_LEN = 1536

# ######################## PART 1 — DATA ########################
# =====================================================================
# DuckTalk · Step 1 — build business databases + generate text-to-SQL data
# Kaggle: Settings → Internet ON. CPU is enough for this step.
# Optional input: a Spider dataset (train_spider.json, dev.json, database/).
# Output: /kaggle/working/ducktalk/{dbs,csv,data}
# =====================================================================
import subprocess, sys
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "duckdb", "datasets"], check=False)

import os, re, json, glob, shutil, random, sqlite3, datetime as dt
from collections import Counter
import numpy as np
import pandas as pd
import duckdb

# ----------------------------- config --------------------------------
OUT = os.environ.get("DUCKTALK_OUT", "/kaggle/working/ducktalk")
SEED = 42
N_TRAIN    = 18   # examples per template per training DB (was 25: less template repetition)
N_VAL      = 2    # per template per training DB
N_TEST_DB  = 6    # per template on the unseen DB
N_TEST_TPL = 5    # per held-out template per training DB
HOLDOUT_TEMPLATES = {"T11", "T23", "T26", "T30"}   # question types never seen in training (TEST)
VAL_TEMPLATES     = {"T19", "T29"}                 # NEW: also never trained on → val loss can now detect overfitting
N_VAL_TPL  = 8    # per val template per training DB
AUGMENT = False   # flipped on after the test sets are built, so tests stay identical to the earlier run
P_ENGLISH = 0.45
SPIDER_TRAIN_N, SPIDER_DEV_N = 1400, 200

for d in ["dbs", "csv", "data", "spider_dbs"]:
    os.makedirs(f"{OUT}/{d}", exist_ok=True)

SYSTEM = ("You are DuckTalk, an offline assistant that turns business questions written in "
          "English or Roman Urdu into one DuckDB SQL query. Use only the tables and columns in "
          "the schema. Reply with the SQL query only, no explanation.")

# ----------------------------- static data ---------------------------
CITIES = [("Karachi", "Sindh", .20), ("Lahore", "Punjab", .16), ("Islamabad", "Islamabad Capital Territory", .08),
          ("Rawalpindi", "Punjab", .07), ("Faisalabad", "Punjab", .08), ("Multan", "Punjab", .07),
          ("Peshawar", "Khyber Pakhtunkhwa", .07), ("Quetta", "Balochistan", .05), ("Hyderabad", "Sindh", .07),
          ("Sialkot", "Punjab", .05), ("Gujranwala", "Punjab", .05), ("Sukkur", "Sindh", .05)]
PREFIXES = ["Al-Madina", "Bismillah", "Faisal", "Rehman", "Noor", "Shaheen", "Khyber", "Indus", "Ravi", "Mehran",
            "Crescent", "Sitara", "Hamza", "Zam Zam", "Pak", "Royal", "Hilal", "Ittefaq", "Saba", "Qadri",
            "Chenab", "Margalla", "Gulshan", "Anmol"]
METHODS = ["cash", "bank_transfer", "jazzcash", "easypaisa", "cheque"]
METHOD_W = [.35, .25, .15, .10, .15]
METHOD_LABEL = {"cash": "cash", "bank_transfer": "bank transfer", "jazzcash": "JazzCash",
                "easypaisa": "Easypaisa", "cheque": "cheque"}
MONTHS = ["January", "February", "March", "April", "May", "June", "July", "August",
          "September", "October", "November", "December"]

FMCG = [("Tea Leaves 950g", "Beverages", 1450), ("Green Tea 30 Bags", "Beverages", 420), ("Instant Coffee 100g", "Beverages", 980),
        ("Mango Juice 1L", "Beverages", 310), ("Cooking Oil 5L", "Edible Oil", 2950), ("Banaspati Ghee 1kg", "Edible Oil", 640),
        ("Sunflower Oil 3L", "Edible Oil", 2100), ("Basmati Rice 5kg", "Grains", 1850), ("Wheat Flour 10kg", "Grains", 1250),
        ("Red Lentils 1kg", "Grains", 380), ("Detergent Powder 1kg", "Home Care", 520), ("Dishwash Bar 3pk", "Home Care", 210),
        ("Floor Cleaner 1L", "Home Care", 450), ("Bath Soap 4pk", "Personal Care", 560), ("Shampoo 400ml", "Personal Care", 890),
        ("Toothpaste 150g", "Personal Care", 320), ("Biscuits Family Pack", "Snacks", 280), ("Potato Chips 100g", "Snacks", 150),
        ("Nimko Mix 400g", "Snacks", 340), ("Milk Pack 1L", "Dairy", 290), ("Yogurt 1kg", "Dairy", 260), ("Butter 200g", "Dairy", 520)]
PHARMA = [("Paracetamol 500mg x100", "Analgesic", 350), ("Ibuprofen 400mg x30", "Analgesic", 280), ("Diclofenac Gel 50g", "Analgesic", 410),
          ("Amoxicillin 500mg x20", "Antibiotic", 520), ("Azithromycin 250mg x6", "Antibiotic", 640), ("Ciprofloxacin 500mg x10", "Antibiotic", 470),
          ("Cefixime 400mg x5", "Antibiotic", 890), ("Metformin 500mg x50", "Antidiabetic", 310), ("Glimepiride 2mg x30", "Antidiabetic", 450),
          ("Insulin Glargine Pen", "Antidiabetic", 3200), ("Omeprazole 20mg x14", "Gastro", 290), ("ORS Sachets x20", "Gastro", 240),
          ("Loperamide 2mg x10", "Gastro", 120), ("Amlodipine 5mg x30", "Cardio", 380), ("Losartan 50mg x30", "Cardio", 520),
          ("Atorvastatin 20mg x30", "Cardio", 690), ("Cetirizine 10mg x10", "Allergy", 150), ("Loratadine 10mg x10", "Allergy", 180),
          ("Salbutamol Inhaler", "Respiratory", 560), ("Cough Syrup 120ml", "Respiratory", 230), ("Vitamin D3 Drops", "Supplements", 340),
          ("Multivitamin x30", "Supplements", 780)]
ELEC = [("LED Bulb 12W", "Lighting", 350), ("Tube Light 20W", "Lighting", 650), ("Solar Lantern", "Lighting", 3800),
        ("Ceiling Fan 56in", "Fans", 14500), ("Pedestal Fan", "Fans", 9800), ("Exhaust Fan 12in", "Fans", 4200),
        ("UPS 1000VA", "Power Backup", 24500), ("Solar Panel 550W", "Power Backup", 32000), ("Lithium Battery 100Ah", "Power Backup", 95000),
        ("Inverter 3kW", "Power Backup", 68000), ("Smart LED TV 43in", "TV and Audio", 72000), ("Bluetooth Speaker", "TV and Audio", 6500),
        ("Soundbar", "TV and Audio", 18500), ("Electric Iron", "Home Appliances", 4300), ("Electric Kettle", "Home Appliances", 3900),
        ("Juicer Blender", "Home Appliances", 8900), ("Microwave Oven 25L", "Home Appliances", 29500), ("Room Heater", "Home Appliances", 7600),
        ("Extension Board 6-way", "Accessories", 1200), ("Voltage Stabilizer", "Accessories", 8500), ("Mobile Charger 25W", "Accessories", 1800),
        ("USB Cable 1m", "Accessories", 450)]
TEXTILE = [("Lawn Printed", "Lawn", 950), ("Lawn Embroidered", "Lawn", 1650), ("Cambric Plain", "Cotton", 780),
           ("Khaddar Printed", "Khaddar", 1100), ("Khaddar Plain", "Khaddar", 890), ("Linen Dyed", "Linen", 1350),
           ("Karandi", "Wool Blend", 1500), ("Marina", "Wool Blend", 980), ("Chiffon Embroidered", "Chiffon", 2400),
           ("Chiffon Plain", "Chiffon", 1200), ("Silk Raw", "Silk", 3200), ("Organza", "Silk", 2100), ("Velvet", "Velvet", 2800),
           ("Net Embroidered", "Net", 2600), ("Cotton Satin", "Cotton", 1050), ("Wash and Wear", "Blended", 720),
           ("Boski", "Blended", 1250), ("Jacquard", "Blended", 1450)]

def M(C, C_id, C_name, C_prov, P, P_id, P_name, P_city, P_type, P_credit, P_joined,
      PR, PR_id, PR_name, PR_cat, PR_price, S, S_id, S_party, S_prod, S_qty, S_amount, S_date,
      Y, Y_id, Y_party, Y_amount, Y_date, Y_method):
    return dict(locals())

DBS = {
    "fmcg_distribution": dict(split="train", products=FMCG, qty=(5, 200), n_parties=60, n_sales=2600,
        types=["wholesale", "retail", "modern_trade"],
        suffixes=["Traders", "Distributors", "Enterprises", "Agencies", "and Sons", "Trading Co"],
        m=M("cities", "city_id", "city_name", "province", "distributors", "distributor_id", "distributor_name", "city_id",
            "channel", "credit_limit", "joined_on", "skus", "sku_id", "sku_name", "category", "unit_price",
            "invoices", "invoice_id", "distributor_id", "sku_id", "quantity", "invoice_amount", "invoice_date",
            "recoveries", "recovery_id", "distributor_id", "amount_received", "recovery_date", "payment_mode"),
        nouns=dict(pn="distributor", pns="distributors", sn="invoice", sns="invoices", yn="recovery", yns="recoveries",
                   yu="wasooli", prn="SKU", prns="SKUs", typen="channel", catn="category")),
    "pharma_supply": dict(split="train", products=PHARMA, qty=(5, 300), n_parties=60, n_sales=2600,
        types=["hospital", "pharmacy", "clinic"],
        suffixes=["Pharmacy", "Medical Store", "Hospital", "Clinic", "Medicos", "Health Care"],
        m=M("locations", "location_id", "location_name", "province", "customers", "customer_id", "customer_name", "location_id",
            "customer_type", "credit_limit", "registered_on", "medicines", "medicine_id", "medicine_name", "therapeutic_class", "price",
            "orders", "order_id", "customer_id", "medicine_id", "units", "order_value", "order_date",
            "payments", "payment_id", "customer_id", "amount", "paid_on", "method"),
        nouns=dict(pn="customer", pns="customers", sn="order", sns="orders", yn="payment", yns="payments",
                   yu="payment", prn="medicine", prns="medicines", typen="customer type", catn="therapeutic class")),
    "electronics_dealers": dict(split="train", products=ELEC, qty=(1, 40), n_parties=60, n_sales=2600,
        types=["A", "B", "C"],
        suffixes=["Electronics", "Electric House", "Solar Centre", "Appliances", "Traders", "Mart"],
        m=M("towns", "town_id", "town", "province", "shops", "shop_id", "shop_name", "town_id",
            "tier", "credit_limit", "onboarded_date", "items", "item_id", "item_name", "item_category", "list_price",
            "sales", "sale_id", "shop_id", "item_id", "qty", "sale_total", "sale_date",
            "collections", "collection_id", "shop_id", "collected_amount", "collection_date", "channel"),
        nouns=dict(pn="shop", pns="shops", sn="sale", sns="sales", yn="collection", yns="collections",
                   yu="collection", prn="item", prns="items", typen="tier", catn="category")),
    # ---- held-out DB: never used for training (unseen schema) ----
    "textile_wholesale": dict(split="test", products=TEXTILE, qty=(10, 400), n_parties=50, n_sales=2200,
        types=["bridal", "casual", "kids"],
        suffixes=["Fabrics", "Cloth House", "Textiles", "Boutique", "Collection", "Silk House"],
        m=M("districts", "district_id", "district_name", "province", "retailers", "retailer_id", "retailer_name", "district_id",
            "segment", "credit_cap", "start_date", "fabrics", "fabric_id", "fabric_name", "fabric_type", "rate_per_meter",
            "bookings", "booking_id", "retailer_id", "fabric_id", "meters", "booking_amount", "booking_date",
            "receipts", "receipt_id", "retailer_id", "receipt_amount", "receipt_date", "mode"),
        nouns=dict(pn="retailer", pns="retailers", sn="booking", sns="bookings", yn="receipt", yns="receipts",
                   yu="receipt", prn="fabric", prns="fabrics", typen="segment", catn="fabric type")),
}

# ----------------------------- helpers -------------------------------
def nice_round(x):
    if x <= 0: return 0
    mag = 10 ** max(0, int(np.floor(np.log10(x))) - 1)
    return int(round(x / mag) * mag)

def fmt_amt(a, lang, r):
    if lang == "ur" and a >= 100000 and a % 100000 == 0 and r.random() < 0.7:
        return f"{a // 100000} lakh"
    return f"{a:,}" if r.random() < 0.5 else str(a)

def schema_tables(m):
    ref = lambda t, c: f"INTEGER REFERENCES {t}({c})"
    return [
        (m["C"],  [(m["C_id"], "INTEGER PRIMARY KEY"), (m["C_name"], "VARCHAR"), (m["C_prov"], "VARCHAR")]),
        (m["P"],  [(m["P_id"], "INTEGER PRIMARY KEY"), (m["P_name"], "VARCHAR"), (m["P_city"], ref(m["C"], m["C_id"])),
                   (m["P_type"], "VARCHAR"), (m["P_credit"], "DOUBLE"), (m["P_joined"], "DATE")]),
        (m["PR"], [(m["PR_id"], "INTEGER PRIMARY KEY"), (m["PR_name"], "VARCHAR"), (m["PR_cat"], "VARCHAR"), (m["PR_price"], "DOUBLE")]),
        (m["S"],  [(m["S_id"], "INTEGER PRIMARY KEY"), (m["S_party"], ref(m["P"], m["P_id"])), (m["S_prod"], ref(m["PR"], m["PR_id"])),
                   (m["S_qty"], "INTEGER"), (m["S_amount"], "DOUBLE"), (m["S_date"], "DATE")]),
        (m["Y"],  [(m["Y_id"], "INTEGER PRIMARY KEY"), (m["Y_party"], ref(m["P"], m["P_id"])), (m["Y_amount"], "DOUBLE"),
                   (m["Y_date"], "DATE"), (m["Y_method"], "VARCHAR")]),
    ]

def prompt_schema(m, types, categories):
    comments = {
        (m["C"], m["C_name"]): "-- e.g. " + ", ".join(c[0] for c in CITIES),
        (m["C"], m["C_prov"]): "-- one of: " + ", ".join(sorted({c[1] for c in CITIES})),
        (m["P"], m["P_type"]): "-- one of: " + ", ".join(types),
        (m["PR"], m["PR_cat"]): "-- one of: " + ", ".join(categories),
        (m["Y"], m["Y_method"]): "-- one of: " + ", ".join(METHODS),
    }
    out = []
    for t, cols in schema_tables(m):
        body = []
        for i, (c, typ) in enumerate(cols):
            sep = "," if i < len(cols) - 1 else ""
            cm = comments.get((t, c), "")
            body.append(f"  {c} {typ}{sep}" + (f"  {cm}" if cm else ""))
        out.append(f"CREATE TABLE {t} (\n" + "\n".join(body) + "\n);")
    return "\n".join(out)

def glossary(m, n):
    return (f"- sales amount = {m['S']}.{m['S_amount']}; payments received = {m['Y']}.{m['Y_amount']}\n"
            f"- outstanding balance (udhaar, baqi) = total sales amount minus total payments received, per {n['pn']}\n"
            f"- recovery ratio (wasooli %) = 100 * total payments received / total sales amount\n"
            f"- 'bikri' / 'sale' refers to {m['S']}; 'wasooli' / 'payment' refers to {m['Y']}")

# ----------------------------- build DBs -----------------------------
def build_db(db_id, spec, seed):
    rs = np.random.RandomState(seed)
    m = spec["m"]
    end = dt.date(2026, 10, 31)

    cities = pd.DataFrame({m["C_id"]: range(1, len(CITIES) + 1),
                           m["C_name"]: [c[0] for c in CITIES], m["C_prov"]: [c[1] for c in CITIES]})
    w = np.array([c[2] for c in CITIES]); w = w / w.sum()

    combos = [f"{p} {s}" for p in PREFIXES for s in spec["suffixes"]]
    rs.shuffle(combos)
    n_p = spec["n_parties"]
    joined = [dt.date.fromordinal(int(v)) for v in
              rs.randint(dt.date(2022, 1, 1).toordinal(), dt.date(2026, 6, 30).toordinal() + 1, size=n_p)]
    parties = pd.DataFrame({m["P_id"]: range(1, n_p + 1), m["P_name"]: combos[:n_p],
                            m["P_city"]: rs.choice(cities[m["C_id"]].values, size=n_p, p=w),
                            m["P_type"]: rs.choice(spec["types"], size=n_p),
                            m["P_credit"]: 0.0, m["P_joined"]: joined})

    prods = spec["products"]
    products = pd.DataFrame({m["PR_id"]: range(1, len(prods) + 1), m["PR_name"]: [p[0] for p in prods],
                             m["PR_cat"]: [p[1] for p in prods], m["PR_price"]: [float(p[2]) for p in prods]})

    # sales: a few parties never buy, last 2 products never sell
    n_s = spec["n_sales"]
    pid_all = parties[m["P_id"]].values
    no_sale = set(rs.choice(pid_all, size=max(2, n_p // 20), replace=False).tolist())
    active = [int(p) for p in pid_all if int(p) not in no_sale]
    pw = rs.pareto(1.5, size=len(active)) + 1
    pw = np.minimum(pw, np.percentile(pw, 95)); pw = pw / pw.sum()
    sold_ids = products[m["PR_id"]].values[:-2]
    prw = rs.dirichlet(np.ones(len(sold_ids)))
    s_party = rs.choice(active, size=n_s, p=pw)
    s_prod = rs.choice(sold_ids, size=n_s, p=prw)
    s_qty = rs.randint(spec["qty"][0], spec["qty"][1] + 1, size=n_s)
    price = products.set_index(m["PR_id"])[m["PR_price"]]
    s_amount = np.round(s_qty * price.loc[s_prod].values * rs.uniform(0.9, 1.05, size=n_s), 2)
    jmap = dict(zip(parties[m["P_id"]].astype(int), parties[m["P_joined"]]))
    s_dates = []
    for pid in s_party:
        start = max(jmap[int(pid)], dt.date(2025, 1, 1))
        s_dates.append(dt.date.fromordinal(int(rs.randint(start.toordinal(), end.toordinal() + 1))))
    sales = pd.DataFrame({m["S_id"]: range(1, n_s + 1), m["S_party"]: s_party, m["S_prod"]: s_prod,
                          m["S_qty"]: s_qty, m["S_amount"]: s_amount, m["S_date"]: s_dates})

    # payments + credit limits
    totals = sales.groupby(m["S_party"])[m["S_amount"]].sum()
    first_sale = sales.groupby(m["S_party"])[m["S_date"]].min()
    rows, credit = [], {}
    for pid in pid_all:
        pid = int(pid)
        if pid not in totals.index:
            credit[pid] = float(nice_round(rs.uniform(1e5, 1e6))); continue
        tot = float(totals[pid])
        credit[pid] = float(nice_round(tot * rs.uniform(0.05, 0.6)))
        if rs.rand() < 0.07:      # never paid anything
            continue
        k = rs.randint(3, 20)
        parts = rs.dirichlet(np.ones(k)) * tot * rs.uniform(0.35, 1.0)
        st = first_sale[pid]
        for amt in parts:
            d = dt.date.fromordinal(int(rs.randint(st.toordinal(), end.toordinal() + 1)))
            rows.append((pid, round(float(amt), 2), d, str(rs.choice(METHODS, p=METHOD_W))))
    pay = pd.DataFrame(rows, columns=[m["Y_party"], m["Y_amount"], m["Y_date"], m["Y_method"]])
    pay.insert(0, m["Y_id"], range(1, len(pay) + 1))
    parties[m["P_credit"]] = parties[m["P_id"]].astype(int).map(credit)

    # write DuckDB file
    path = f"{OUT}/dbs/{db_id}.duckdb"
    if os.path.exists(path): os.remove(path)
    con = duckdb.connect(path)
    for (tname, cols), df in zip(schema_tables(m), [cities, parties, products, sales, pay]):
        df = df[[c for c, _ in cols]].copy()
        types = {c: t.split()[0] for c, t in cols}
        for c, t in types.items():
            if t == "DATE": df[c] = pd.to_datetime(df[c])
        con.execute(f"CREATE TABLE {tname} (" + ", ".join(f"{c} {t}" for c, t in types.items()) + ")")
        con.register("tmp_df", df)
        con.execute(f"INSERT INTO {tname} SELECT " + ", ".join(f"CAST({c} AS {t})" for c, t in types.items()) + " FROM tmp_df")
        con.unregister("tmp_df")
        if spec["split"] == "test":   # CSVs for the demo
            os.makedirs(f"{OUT}/csv/{db_id}", exist_ok=True)
            con.execute(f"COPY {tname} TO '{OUT}/csv/{db_id}/{tname}.csv' (HEADER)")
    con.close()

    categories = list(dict.fromkeys(p[1] for p in prods))
    ctx = dict(
        cities=sorted(set(cities.loc[cities[m["C_id"]].isin(parties[m["P_city"]]), m["C_name"]])),
        parties=parties.loc[parties[m["P_id"]].isin(active), m["P_name"]].tolist(),
        products=products.loc[products[m["PR_id"]].isin(sold_ids), m["PR_name"]].tolist(),
        categories=sorted(set(products.loc[products[m["PR_id"]].isin(sold_ids), m["PR_cat"]])),
        prices=products[m["PR_price"]].values, party_totals=totals.values)
    return dict(path=path, split=spec["split"], m=m, nouns=spec["nouns"], ctx=ctx,
                schema=prompt_schema(m, spec["types"], categories), glossary=glossary(m, spec["nouns"]),
                rows=dict(parties=len(parties), sales=len(sales), payments=len(pay)))

# ----------------------------- templates -----------------------------
def s_city(r, c, l):    return dict(city=r.choice(c["cities"]))
def s_month(r, c, l):
    y = r.choice([2025, 2026]); mo = r.randint(1, 12 if y == 2025 else 10)
    return dict(year=y, month_num=mo, month=MONTHS[mo - 1])
def s_top(r, c, l):     return dict(n=r.choice([3, 5, 10]))
def s_method(r, c, l):
    k = r.choice(METHODS); return dict(method=k, method_label=METHOD_LABEL[k])
def s_party(r, c, l):   return dict(party=r.choice(c["parties"]))
def s_product(r, c, l): return dict(product=r.choice(c["products"]))
def s_price(r, c, l):
    v = nice_round(float(np.quantile(c["prices"], r.uniform(0.4, 0.8)))); return dict(price=v, price_txt=fmt_amt(v, l, r))
def s_amt(r, c, l):
    v = nice_round(float(np.quantile(c["party_totals"], r.uniform(0.5, 0.85)))); return dict(amt=v, amt_txt=fmt_amt(v, l, r))
def s_range(r, c, l):
    s0, e0 = dt.date(2025, 1, 1).toordinal(), dt.date(2026, 10, 31).toordinal()
    a = r.randint(s0, e0 - 30); b = r.randint(a + 7, min(e0, a + 200))
    d1, d2 = dt.date.fromordinal(a), dt.date.fromordinal(b)
    f = (lambda d: d.isoformat()) if r.random() < 0.5 else (lambda d: f"{d.day} {MONTHS[d.month - 1]} {d.year}")
    return dict(d1=d1.isoformat(), d2=d2.isoformat(), d1_txt=f(d1), d2_txt=f(d2))

PARTY_CTE = ("WITH s AS (SELECT {S_party} AS pid, SUM({S_amount}) AS sales FROM {S} GROUP BY 1), "
             "y AS (SELECT {Y_party} AS pid, SUM({Y_amount}) AS paid FROM {Y} GROUP BY 1) ")

def T(id, en, ur, slots, sql): return dict(id=id, en=en, ur=ur, slots=slots, sql=sql)

TEMPLATES = [
 T("T01", ["How many {pns} are there in {city}?", "Count the {pns} located in {city}.", "What is the number of {pns} in {city}?"],
          ["{city} mein kitne {pns} hain?", "{city} mein total kitne {pns} hain?", "{city} ke {pns} ki tadaad batao"], s_city,
   "SELECT COUNT(*) AS n FROM {P} p JOIN {C} c ON p.{P_city} = c.{C_id} WHERE c.{C_name} = '{city}'"),
 T("T02", ["List all {pns} in {city}.", "Which {pns} are based in {city}?", "Show the names of {pns} from {city}."],
          ["{city} ke saare {pns} ke naam dikhao", "{city} mein kaun kaun se {pns} hain?", "{city} wale {pns} ki list do"], s_city,
   "SELECT p.{P_name} FROM {P} p JOIN {C} c ON p.{P_city} = c.{C_id} WHERE c.{C_name} = '{city}' ORDER BY p.{P_name}"),
 T("T03", ["What was the total {sn} amount in {month} {year}?", "Total sales value for {month} {year}?", "How much did we sell in {month} {year}?"],
          ["{month} {year} mein total bikri kitni hui?", "{month} {year} ki total sale kitni thi?", "{month} {year} mein kitne ka maal bika?"], s_month,
   "SELECT SUM({S_amount}) AS total FROM {S} WHERE EXTRACT(YEAR FROM {S_date}) = {year} AND EXTRACT(MONTH FROM {S_date}) = {month_num}"),
 T("T04", ["What are the total sales to {pns} in {city}?", "How much did {pns} in {city} buy in total?"],
          ["{city} ke {pns} ki total sale kitni hai?", "{city} mein total kitni bikri hui?"], s_city,
   "SELECT SUM(s.{S_amount}) AS total FROM {S} s JOIN {P} p ON s.{S_party} = p.{P_id} JOIN {C} c ON p.{P_city} = c.{C_id} WHERE c.{C_name} = '{city}'"),
 T("T05", ["Top {n} {pns} by total sales amount.", "Which {n} {pns} have the highest sales?"],
          ["sab se zyada sale wale {n} {pns} kaun se hain?", "sale ke hisaab se top {n} {pns} batao"], s_top,
   "SELECT p.{P_name}, SUM(s.{S_amount}) AS total_sales FROM {S} s JOIN {P} p ON s.{S_party} = p.{P_id} GROUP BY p.{P_name} ORDER BY total_sales DESC LIMIT {n}"),
 T("T06", ["Top {n} {prns} by quantity sold.", "Which {n} {prns} sold the most units?"],
          ["sab se zyada bikne wale {n} {prns} kaun se hain?", "quantity ke hisaab se top {n} {prns} dikhao"], s_top,
   "SELECT pr.{PR_name}, SUM(s.{S_qty}) AS total_qty FROM {S} s JOIN {PR} pr ON s.{S_prod} = pr.{PR_id} GROUP BY pr.{PR_name} ORDER BY total_qty DESC LIMIT {n}"),
 T("T07", ["How much was received through {method_label}?", "Total {yns} received via {method_label}?"],
          ["{method_label} se total kitni {yu} hui?", "{method_label} ke zariye kitne paise aaye?"], s_method,
   "SELECT SUM({Y_amount}) AS total FROM {Y} WHERE {Y_method} = '{method}'"),
 T("T08", ["Which {pns} in {city} have a recovery ratio below {t}%?", "List {pns} from {city} whose recovery ratio is under {t} percent."],
          ["{city} ke kis {pn} ka recovery ratio {t}% se kam hai?", "{city} mein kin {pns} ki wasooli {t} percent se kam hai?"],
   lambda r, c, l: {**s_city(r, c, l), "t": r.choice([50, 60, 70, 75, 80, 85, 90])},
   PARTY_CTE + "SELECT p.{P_name}, ROUND(100.0 * COALESCE(y.paid, 0) / s.sales, 2) AS recovery_ratio FROM {P} p JOIN {C} c ON p.{P_city} = c.{C_id} "
   "JOIN s ON s.pid = p.{P_id} LEFT JOIN y ON y.pid = p.{P_id} WHERE c.{C_name} = '{city}' AND 100.0 * COALESCE(y.paid, 0) / s.sales < {t}"),
 T("T09", ["What is the outstanding balance of {party}?", "How much does {party} still owe?"],
          ["{party} ka kitna udhaar baqi hai?", "{party} ka outstanding balance kya hai?"], s_party,
   "SELECT ROUND((SELECT COALESCE(SUM(s.{S_amount}), 0) FROM {S} s JOIN {P} p ON s.{S_party} = p.{P_id} WHERE p.{P_name} = '{party}') - "
   "(SELECT COALESCE(SUM(y.{Y_amount}), 0) FROM {Y} y JOIN {P} p ON y.{Y_party} = p.{P_id} WHERE p.{P_name} = '{party}'), 2) AS outstanding"),
 T("T10", ["Which {pns} have exceeded their credit limit?", "List {pns} whose outstanding balance is more than their credit limit."],
          ["kin {pns} ka udhaar credit limit se zyada ho gaya hai?", "credit limit cross karne wale {pns} dikhao"], None,
   PARTY_CTE + "SELECT p.{P_name}, ROUND(s.sales - COALESCE(y.paid, 0), 2) AS outstanding, p.{P_credit} FROM {P} p JOIN s ON s.pid = p.{P_id} "
   "LEFT JOIN y ON y.pid = p.{P_id} WHERE s.sales - COALESCE(y.paid, 0) > p.{P_credit}"),
 T("T11", ["Which {pns} made no {yns} in {month} {year}?", "{pns} with zero payments in {month} {year}?"],
          ["{month} {year} mein kin {pns} ne koi payment nahi ki?", "{month} {year} mein jin {pns} se koi wasooli nahi hui unke naam"], s_month,
   "SELECT p.{P_name} FROM {P} p WHERE p.{P_id} NOT IN (SELECT {Y_party} FROM {Y} WHERE EXTRACT(YEAR FROM {Y_date}) = {year} AND EXTRACT(MONTH FROM {Y_date}) = {month_num})"),
 T("T12", ["Average {sn} amount by province.", "What is the average {sn} value in each province?"],
          ["har province mein average {sn} kitni hai?", "province wise average {sn} amount batao"], None,
   "SELECT c.{C_prov}, ROUND(AVG(s.{S_amount}), 2) AS avg_amount FROM {S} s JOIN {P} p ON s.{S_party} = p.{P_id} JOIN {C} c ON p.{P_city} = c.{C_id} GROUP BY c.{C_prov}"),
 T("T13", ["Show monthly sales totals for {year}.", "Month-wise sales for {year}?"],
          ["{year} ki mahana sale dikhao", "{year} mein har mahine kitni bikri hui?"], lambda r, c, l: dict(year=r.choice([2025, 2026])),
   "SELECT EXTRACT(MONTH FROM {S_date}) AS month, SUM({S_amount}) AS total FROM {S} WHERE EXTRACT(YEAR FROM {S_date}) = {year} GROUP BY 1 ORDER BY 1"),
 T("T14", ["Which {catn} has the highest sales?", "Top selling {catn} by amount?"],
          ["kis {catn} ki sab se zyada sale hai?", "sab se zyada bikne wali {catn} kaun si hai?"], None,
   "SELECT pr.{PR_cat}, SUM(s.{S_amount}) AS total FROM {S} s JOIN {PR} pr ON s.{S_prod} = pr.{PR_id} GROUP BY pr.{PR_cat} ORDER BY total DESC LIMIT 1"),
 T("T15", ["How many {sns} include {product}?", "Number of {sns} for {product}?"],
          ["{product} ki kitni {sns} hui hain?", "{product} kitni dafa bika?"], s_product,
   "SELECT COUNT(*) AS n FROM {S} s JOIN {PR} pr ON s.{S_prod} = pr.{PR_id} WHERE pr.{PR_name} = '{product}'"),
 T("T16", ["Which {pns} joined in {year}?", "List {pns} onboarded during {year}."],
          ["{year} mein kaun se naye {pns} shamil hue?", "{year} mein join karne wale {pns} dikhao"], lambda r, c, l: dict(year=r.randint(2022, 2026)),
   "SELECT {P_name} FROM {P} WHERE EXTRACT(YEAR FROM {P_joined}) = {year}"),
 T("T17", ["Which {prns} cost more than Rs {price_txt}?", "List {prns} priced above {price_txt} rupees."],
          ["{price_txt} rupay se mehngi {prns} kaun si hain?", "jin {prns} ki qeemat {price_txt} se zyada hai unhein dikhao"], s_price,
   "SELECT {PR_name}, {PR_price} FROM {PR} WHERE {PR_price} > {price}"),
 T("T18", ["Total sales by {typen}.", "Break down the sales amount by {typen}."],
          ["{typen} ke hisaab se total sale dikhao", "har {typen} ki total bikri kitni hai?"], None,
   "SELECT p.{P_type}, SUM(s.{S_amount}) AS total FROM {S} s JOIN {P} p ON s.{S_party} = p.{P_id} GROUP BY p.{P_type}"),
 T("T19", ["Which city has the most {pns}?", "City with the highest number of {pns}?"],
          ["kis shehar mein sab se zyada {pns} hain?", "sab se zyada {pns} kis city mein hain?"], None,
   "SELECT c.{C_name}, COUNT(*) AS n FROM {P} p JOIN {C} c ON p.{P_city} = c.{C_id} GROUP BY c.{C_name} ORDER BY n DESC LIMIT 1"),
 T("T20", ["Which {pns} bought {cat} products?", "List {pns} that purchased from the {cat} {catn}."],
          ["kin {pns} ne {cat} kharida?", "{cat} lene wale {pns} ke naam batao"], lambda r, c, l: dict(cat=r.choice(c["categories"])),
   "SELECT DISTINCT p.{P_name} FROM {S} s JOIN {P} p ON s.{S_party} = p.{P_id} JOIN {PR} pr ON s.{S_prod} = pr.{PR_id} WHERE pr.{PR_cat} = '{cat}'"),
 T("T21", ["How many {yns} were made with each payment method?", "Count of {yns} by method."],
          ["har payment method se kitni {yns} hui?", "method wise {yu} ki ginti batao"], None,
   "SELECT {Y_method}, COUNT(*) AS n FROM {Y} GROUP BY {Y_method}"),
 T("T22", ["What is the largest single {sn} and which {pn} made it?", "Biggest {sn} by amount, with the {pn} name."],
          ["sab se bari {sn} kis {pn} ki thi aur kitne ki thi?", "sab se bara single order kis {pn} ka hai?"], None,
   "SELECT p.{P_name}, s.{S_amount} FROM {S} s JOIN {P} p ON s.{S_party} = p.{P_id} ORDER BY s.{S_amount} DESC LIMIT 1"),
 T("T23", ["How many units of {product} were sold in {city}?", "Total quantity of {product} sold to {pns} in {city}?"],
          ["{city} mein {product} ke kitne units bike?", "{city} mein {product} quantity mein kitna bika?"],
   lambda r, c, l: {**s_city(r, c, l), **s_product(r, c, l)},
   "SELECT SUM(s.{S_qty}) AS total_qty FROM {S} s JOIN {PR} pr ON s.{S_prod} = pr.{PR_id} JOIN {P} p ON s.{S_party} = p.{P_id} "
   "JOIN {C} c ON p.{P_city} = c.{C_id} WHERE pr.{PR_name} = '{product}' AND c.{C_name} = '{city}'"),
 T("T24", ["Which {pns} have bought goods but never paid anything?", "List {pns} with purchases and no {yns} at all."],
          ["kin {pns} ne maal liya lekin ek rupaya bhi nahi diya?", "jin {pns} se abhi tak koi {yu} nahi hui unke naam"], None,
   "SELECT DISTINCT p.{P_name} FROM {P} p JOIN {S} s ON s.{S_party} = p.{P_id} WHERE p.{P_id} NOT IN (SELECT {Y_party} FROM {Y})"),
 T("T25", ["What was the average {yn} amount in {month} {year}?", "Average payment size in {month} {year}?"],
          ["{month} {year} mein average {yu} kitni thi?", "{month} {year} ki average payment batao"], s_month,
   "SELECT ROUND(AVG({Y_amount}), 2) AS avg_amount FROM {Y} WHERE EXTRACT(YEAR FROM {Y_date}) = {year} AND EXTRACT(MONTH FROM {Y_date}) = {month_num}"),
 T("T26", ["Show the recovery ratio for each province.", "Province-wise recovery percentage?"],
          ["province wise recovery ratio dikhao", "har province ki wasooli percentage kya hai?"], None,
   "WITH s AS (SELECT c.{C_prov} AS prov, SUM(x.{S_amount}) AS sales FROM {S} x JOIN {P} p ON x.{S_party} = p.{P_id} JOIN {C} c ON p.{P_city} = c.{C_id} GROUP BY 1), "
   "y AS (SELECT c.{C_prov} AS prov, SUM(z.{Y_amount}) AS paid FROM {Y} z JOIN {P} p ON z.{Y_party} = p.{P_id} JOIN {C} c ON p.{P_city} = c.{C_id} GROUP BY 1) "
   "SELECT s.prov, ROUND(100.0 * COALESCE(y.paid, 0) / s.sales, 2) AS recovery_ratio FROM s LEFT JOIN y ON s.prov = y.prov"),
 T("T27", ["What were total sales between {d1_txt} and {d2_txt}?", "Sales amount from {d1_txt} to {d2_txt}?"],
          ["{d1_txt} se {d2_txt} tak total sale kitni hui?", "{d1_txt} aur {d2_txt} ke darmiyan kitni bikri hui?"], s_range,
   "SELECT SUM({S_amount}) AS total FROM {S} WHERE {S_date} BETWEEN DATE '{d1}' AND DATE '{d2}'"),
 T("T28", ["Which {pns} have total sales above Rs {amt_txt}?", "List {pns} whose purchases exceed {amt_txt} rupees."],
          ["kin {pns} ki total sale {amt_txt} rupay se zyada hai?", "{amt_txt} se zyada kharidari karne wale {pns} dikhao"], s_amt,
   "SELECT p.{P_name}, SUM(s.{S_amount}) AS total_sales FROM {S} s JOIN {P} p ON s.{S_party} = p.{P_id} GROUP BY p.{P_name} HAVING SUM(s.{S_amount}) > {amt}"),
 T("T29", ["Which {prns} has {party} bought?", "List the distinct {prns} purchased by {party}."],
          ["{party} ne kaun kaun si {prns} li hain?", "{party} ki kharidi hui {prns} dikhao"], s_party,
   "SELECT DISTINCT pr.{PR_name} FROM {S} s JOIN {PR} pr ON s.{S_prod} = pr.{PR_id} JOIN {P} p ON s.{S_party} = p.{P_id} WHERE p.{P_name} = '{party}'"),
 T("T30", ["What percentage of total {yns} came through {method_label}?", "Share of {method_label} in total {yns}?"],
          ["total {yu} ka kitna percent {method_label} se aaya?", "{yns} mein {method_label} ka share kitna hai?"], s_method,
   "SELECT ROUND(100.0 * SUM(CASE WHEN {Y_method} = '{method}' THEN {Y_amount} ELSE 0 END) / SUM({Y_amount}), 2) AS pct FROM {Y}"),
]

# ---------- NEW: extra phrasings (added to training templates only AFTER test sets are built) ----------
EXTRA_PHRASES = {
 "T01": (["Number of {pns} we have in {city}?", "{city} has how many {pns}?", "Give me the count of {pns} in {city}."],
         ["{city} mein hamare kitne {pns} hain?", "{city} ke kitne {pns} registered hain?", "{city} wale {pns} kitne hain bhai?", "{city} mein {pns} ginti mein kitne hain?"]),
 "T02": (["Names of all {pns} in {city}, please.", "Who are our {pns} in {city}?", "Give me the {pns} list for {city}."],
         ["{city} mein jo {pns} hain unke naam batao", "{city} ke {pns} kaun hain?", "mujhe {city} ke sab {pns} chahiye", "{city} ke tamam {pns} ki list"]),
 "T03": (["Total {sn} value in {month} {year}?", "What did {month} {year} sales add up to?", "Sum of all {sns} for {month} {year}."],
         ["{month} {year} ka total sale amount kya tha?", "{month} {year} mein kul kitni sale hui?", "{month} {year} ki bikri ka total batao", "{month} {year} mein kitne paise ki sale hui"]),
 "T04": (["Total amount sold to {city} {pns}?", "{city}: total sales value?", "How much business did we do in {city}?"],
         ["{city} se total kitna business hua?", "{city} ki kul bikri kitni hai?", "{city} wale {pns} ne total kitne ka maal liya?"]),
 "T05": (["Show the {n} biggest {pns} by sales.", "Our top {n} {pns} by revenue?", "Rank {pns} by total sales and give the first {n}."],
         ["top {n} {pns} kaun hain sale mein?", "jin {pns} ne sab se zyada khareeda, unke top {n} naam", "sale ke lehaz se pehle {n} {pns} dikhao", "sab se bare {n} {pns} kaun se hain?"]),
 "T06": (["Best {n} {prns} by units sold.", "Which {prns} are the top {n} in quantity?", "Show {n} {prns} with highest total quantity."],
         ["kaun si {n} {prns} sab se zyada quantity mein biki?", "units ke hisaab se top {n} {prns}", "sab se zyada bikne wale {n} {prns} ki list"]),
 "T07": (["Total collected via {method_label}?", "How much money came in through {method_label}?", "Sum of {method_label} {yns}."],
         ["{method_label} mein total kitni raqam aayi?", "{method_label} wali {yns} ka total kya hai?", "{method_label} se kitne paise mile?"]),
 "T08": (["{city} {pns} with recovery under {t}%?", "Show {pns} in {city} whose recovery is less than {t} percent.", "In {city}, who has recovered less than {t}%?"],
         ["{city} mein recovery {t}% se neeche kin {pns} ki hai?", "{city} ke wo {pns} jinki wasooli {t} percent se kam hai", "{city} mein kis {pn} ki recovery {t} fesad se kam hai?"]),
 "T09": (["Outstanding amount for {party}?", "What is {party}'s pending balance?", "How much is still due from {party}?"],
         ["{party} ki taraf kitne paise baqi hain?", "{party} se abhi kitna lena hai?", "{party} ka balance kitna reh gaya hai?", "{party} ka pending udhaar batao"]),
 "T10": (["Who is over their credit limit?", "Show {pns} with balance above credit limit.", "{pns} breaching their credit limit?"],
         ["credit limit se upar kaun se {pns} hain?", "jin {pns} ka balance limit se zyada hai unke naam", "kis kis {pn} ne credit limit paar kar li hai?"]),
 "T12": (["Average {sn} size per province?", "Province-wise mean {sn} amount.", "For each province, what's the average {sn}?"],
         ["har suba mein average {sn} amount kya hai?", "province ke hisaab se average sale batao", "har province ki ausat {sn} kitni hai?"]),
 "T13": (["Sales per month in {year}?", "Give me {year} sales by month.", "Monthly breakdown of {year} sales."],
         ["{year} mein mahine ke hisaab se sale dikhao", "{year} ki month wise bikri", "{year} ke har mahine ka sale total"]),
 "T14": (["Best performing {catn} by sales?", "Which {catn} brings the most revenue?", "{catn} with the highest sales value?"],
         ["sab se zyada kamai kis {catn} se hui?", "kaun si {catn} sab se zyada biki?", "top {catn} kaun si hai sale mein?"]),
 "T15": (["Count of {sns} containing {product}?", "How often was {product} sold?", "In how many {sns} does {product} appear?"],
         ["{product} kitni martaba bika?", "{product} wali {sns} kitni hain?", "{product} ki total {sns} ginti"]),
 "T16": (["{pns} that joined in {year}?", "Who came on board in {year}?", "New {pns} added in {year}."],
         ["{year} mein kaun se {pns} jure?", "{year} ke naye {pns} ke naam", "{year} mein shuru hone wale {pns}"]),
 "T17": (["{prns} with price over {price_txt}?", "Show {prns} costing above Rs {price_txt}.", "Which {prns} are pricier than {price_txt}?"],
         ["{price_txt} se upar qeemat wali {prns}", "kaun si {prns} {price_txt} rupay se zyada ki hain?", "Rs {price_txt} se mehngi {prns} dikhao"]),
 "T18": (["Sales split by {typen}?", "How much did each {typen} buy?", "{typen}-wise total sales."],
         ["har {typen} ne kitna khareeda?", "{typen} wise sale ka total", "{typen} ke lehaz se bikri batao"]),
 "T20": (["Who purchased {cat}?", "{pns} that bought anything in {cat}.", "Which {pns} ordered {cat} items?"],
         ["{cat} kis kis {pn} ne liya?", "jin {pns} ne {cat} ki kharidari ki", "{cat} khareedne wale {pns} kaun hain?"]),
 "T21": (["Number of {yns} per payment method?", "How many {yns} came through each method?", "Payment method wise count of {yns}."],
         ["har method se kitni martaba payment aayi?", "payment method ke hisaab se {yns} ginti", "kis method se kitni {yns} hui?"]),
 "T22": (["Single biggest {sn} and the {pn} behind it?", "Who placed the highest value {sn}?", "Top {sn} by amount and its {pn}?"],
         ["sab se bara {sn} kis {pn} ne kiya?", "sab se zyada amount wali {sn} kis ki thi?", "highest {sn} kaun se {pn} ki hai?"]),
 "T24": (["{pns} who bought but paid nothing?", "Which {pns} have zero {yns} despite purchases?", "Show {pns} with sales but no payments."],
         ["kin {pns} ne maal to liya par payment nahi ki?", "jinhon ne aaj tak kuch nahi diya wo {pns}", "maal lene ke bawajood {yu} na dene wale {pns}"]),
 "T25": (["Mean {yn} amount for {month} {year}?", "Average {yn} value during {month} {year}?"],
         ["{month} {year} mein ausat {yu} kitni thi?", "{month} {year} ki average {yu} amount", "{month} {year} mein ek payment average kitni thi?"]),
 "T27": (["Total sales from {d1_txt} through {d2_txt}?", "How much did we sell between {d1_txt} and {d2_txt}?"],
         ["{d1_txt} se le kar {d2_txt} tak kitni sale hui?", "{d1_txt} aur {d2_txt} ke beech total bikri", "{d1_txt} - {d2_txt} ki sale ka total"]),
 "T28": (["{pns} with sales over {amt_txt}?", "Who bought more than Rs {amt_txt} in total?", "Show {pns} whose total sales exceed {amt_txt}."],
         ["kin {pns} ne {amt_txt} se zyada ka maal liya?", "{amt_txt} rupay se upar sale wale {pns}", "total kharidari {amt_txt} se zyada kis ki hai?"]),
}

# Roman-Urdu spelling variants (people type the same word many ways)
UR_VARIANTS = {
    "mein": ["me", "main", "mai", "mein"], "hai": ["he", "hy", "hai"], "hain": ["hen", "hain", "hai"],
    "kitni": ["kitni", "ktni", "kitnee"], "kitne": ["kitny", "ktne", "kitne"], "kitna": ["ktna", "kitna"],
    "zyada": ["ziada", "zyda", "zada", "zyada"], "kaun": ["kon", "koun", "kaun"], "kya": ["kia", "kiya", "kya"],
    "batao": ["btao", "bata do", "bataen", "batao"], "dikhao": ["dikhaao", "dikha do", "show karo", "dikhao"],
    "nahi": ["nahin", "nai", "nahi"], "hui": ["hoi", "hui"], "sab se": ["sabse", "sb se", "sab se"],
"shehar": ["sheher", "shahar"], "mahine": ["mahiney", "mahine"],
}
def urdu_spelling_noise(q, r, p=0.35):
    for w, alts in UR_VARIANTS.items():
        q = re.sub(rf"\b{w}\b", lambda m: r.choice(alts) if r.random() < p else m.group(0), q)
    return q

# ----------------------------- generation ----------------------------
PRE_UR = ["bhai ", "yaar ", "zara ", "please ", "sir "]
POST_UR = [" plz", " batao", " jaldi batao", " zara check karo"]

def add_noise(q, lang, r):
    if r.random() < 0.3: q = q.rstrip("?.")
    if lang == "ur":
        if r.random() < 0.2: q = r.choice(PRE_UR) + q
        if r.random() < 0.2: q = q.rstrip("?.") + r.choice(POST_UR)
        if AUGMENT: q = urdu_spelling_noise(q, r)
    elif r.random() < 0.15:
        q = q[0].lower() + q[1:]
    return q

def render(tpl, db, lang, r):
    slots = tpl["slots"](r, db["ctx"], lang) if tpl["slots"] else {}
    d = {**db["m"], **db["nouns"], **slots}
    q = r.choice(tpl[lang]).format(**d)
    if lang == "en": q = q[0].upper() + q[1:]
    return add_noise(q, lang, r), " ".join(tpl["sql"].format(**d).split())

def run_sql(con, sql):
    try: return con.execute(sql).fetchall(), None
    except Exception as e: return None, str(e)

def has_tie(con, sql):
    mm = re.search(r"LIMIT (\d+)$", sql)
    if not mm or "ORDER BY" not in sql: return False
    n = int(mm.group(1))
    rows = con.execute(sql[:mm.start()] + f"LIMIT {n + 1}").fetchall()
    return len(rows) > n and rows[n - 1][-1] == rows[n][-1]

def usable(con, sql):
    rows, err = run_sql(con, sql)
    if err or not rows: return False
    if all(v is None for row in rows for v in row): return False
    return not has_tie(con, sql)

def make_record(split, db_id, engine, db_path, lang, tid, q, sql, schema, gloss):
    user = f"### Schema\n{schema}\n\n" + (f"### Glossary\n{gloss}\n\n" if gloss else "") + f"### Question\n{q}"
    return dict(split=split, db_id=db_id, engine=engine, db_path=db_path, lang=lang, template=tid,
                question=q, gold_sql=sql,
                messages=[{"role": "system", "content": SYSTEM}, {"role": "user", "content": user},
                          {"role": "assistant", "content": sql}])

def gen(tpls, db_ids, n_per, split, r, seen, out):
    for tpl in tpls:
        for db_id in db_ids:
            db, con = DBMETA[db_id], CONS[db_id]
            got = tries = 0
            while got < n_per and tries < n_per * 8:
                tries += 1
                lang = "en" if r.random() < P_ENGLISH else "ur"
                q, sql = render(tpl, db, lang, r)
                key = (db_id, q.lower())
                if key in seen or not usable(con, sql): continue
                seen.add(key); got += 1
                out.append(make_record(split, db_id, "duckdb", db["path"], lang, tpl["id"], q, sql, db["schema"], db["glossary"]))

def write_jsonl(name, rows):
    with open(f"{OUT}/data/{name}", "w", encoding="utf-8") as f:
        for x in rows: f.write(json.dumps(x, ensure_ascii=False) + "\n")
    print(f"  {name:<28} {len(rows):>5}")

# ----------------------------- main ----------------------------------
print("Building databases...")
DBMETA = {}
for i, (db_id, spec) in enumerate(DBS.items()):
    DBMETA[db_id] = build_db(db_id, spec, SEED + i)
    print(f"  {db_id:<22} {DBMETA[db_id]['rows']}  ({spec['split']})")
CONS = {k: duckdb.connect(v["path"], read_only=True) for k, v in DBMETA.items()}

r = random.Random(SEED)
train_dbs = [k for k, v in DBMETA.items() if v["split"] == "train"]
test_dbs  = [k for k, v in DBMETA.items() if v["split"] == "test"]
seen_tpl  = [t for t in TEMPLATES if t["id"] not in HOLDOUT_TEMPLATES | VAL_TEMPLATES]
val_tpl   = [t for t in TEMPLATES if t["id"] in VAL_TEMPLATES]
hold_tpl  = [t for t in TEMPLATES if t["id"] in HOLDOUT_TEMPLATES]

seen, test_db, test_tpl, val, train = set(), [], [], [], []
gen(TEMPLATES, test_dbs, N_TEST_DB, "test_unseen_db", r, seen, test_db)        # tests first, so they're reserved
gen(hold_tpl, train_dbs, N_TEST_TPL, "test_unseen_template", r, seen, test_tpl)
# ---- NEW: augment phrasing AFTER tests are fixed ----
AUGMENT = True
P_ENGLISH = 0.30   # more Roman Urdu in training (general data is all English)
for t in TEMPLATES:
    if t["id"] in EXTRA_PHRASES:
        en_x, ur_x = EXTRA_PHRASES[t["id"]]
        t["en"] = t["en"] + en_x; t["ur"] = t["ur"] + ur_x
gen(val_tpl, train_dbs, N_VAL_TPL, "val", r, seen, val)          # val = unseen question types
gen(seen_tpl, train_dbs, N_TRAIN, "train", r, seen, train)

# ---- hand-written test on the unseen textile DB (38 questions after validation, in our own words) ----
HANDWRITTEN = [
    ("Lahore wale retailers mein se kis ne sab se zyada meters book kiye?",
     "SELECT r.retailer_name, SUM(b.meters) AS total_meters FROM bookings b JOIN retailers r ON b.retailer_id = r.retailer_id JOIN districts d ON r.district_id = d.district_id WHERE d.district_name = 'Lahore' GROUP BY r.retailer_name ORDER BY total_meters DESC LIMIT 1"),
    ("bridal segment ki 2026 mein total booking amount kitni hai?",
     "SELECT SUM(b.booking_amount) AS total FROM bookings b JOIN retailers r ON b.retailer_id = r.retailer_id WHERE r.segment = 'bridal' AND EXTRACT(YEAR FROM b.booking_date) = 2026"),
    ("Which fabric type earns the most revenue per meter?",
     "SELECT f.fabric_type, ROUND(SUM(b.booking_amount) / SUM(b.meters), 2) AS revenue_per_meter FROM bookings b JOIN fabrics f ON b.fabric_id = f.fabric_id GROUP BY f.fabric_type ORDER BY revenue_per_meter DESC LIMIT 1"),
    ("2026 mein Easypaisa se kitni receipts aayi?",
     "SELECT COUNT(*) AS n FROM receipts WHERE mode = 'easypaisa' AND EXTRACT(YEAR FROM receipt_date) = 2026"),
    ("Sindh ke retailers ka total udhaar kitna hai?",
     "WITH s AS (SELECT retailer_id AS pid, SUM(booking_amount) AS sales FROM bookings GROUP BY 1), y AS (SELECT retailer_id AS pid, SUM(receipt_amount) AS paid FROM receipts GROUP BY 1) SELECT ROUND(SUM(s.sales - COALESCE(y.paid, 0)), 2) AS outstanding FROM retailers r JOIN districts d ON r.district_id = d.district_id JOIN s ON s.pid = r.retailer_id LEFT JOIN y ON y.pid = r.retailer_id WHERE d.province = 'Sindh'"),
    ("How many retailers have never placed a booking?",
     "SELECT COUNT(*) AS n FROM retailers WHERE retailer_id NOT IN (SELECT retailer_id FROM bookings)"),
    ("October 2026 mein sab se zyada paisa kis retailer ne diya?",
     "SELECT r.retailer_name, SUM(rc.receipt_amount) AS total FROM receipts rc JOIN retailers r ON rc.retailer_id = r.retailer_id WHERE EXTRACT(YEAR FROM rc.receipt_date) = 2026 AND EXTRACT(MONTH FROM rc.receipt_date) = 10 GROUP BY r.retailer_name ORDER BY total DESC LIMIT 1"),
    ("List fabrics that were never booked.",
     "SELECT fabric_name FROM fabrics WHERE fabric_id NOT IN (SELECT fabric_id FROM bookings)"),
    ("Lawn fabrics ka average rate per meter kya hai?",
     "SELECT ROUND(AVG(rate_per_meter), 2) AS avg_rate FROM fabrics WHERE fabric_type = 'Lawn'"),
]
# ---------- NEW: more hand-written questions (not template-shaped) on the unseen textile DB ----------
HANDWRITTEN += [
    ("Karachi ke kitne retailers ne 2025 mein koi booking nahi ki?",
     "SELECT COUNT(*) AS n FROM retailers r JOIN districts d ON r.district_id = d.district_id WHERE d.district_name = 'Karachi' AND r.retailer_id NOT IN (SELECT retailer_id FROM bookings WHERE EXTRACT(YEAR FROM booking_date) = 2025)"),
    ("What is the average booking size in meters for each segment?",
     "SELECT r.segment, ROUND(AVG(b.meters), 2) AS avg_meters FROM bookings b JOIN retailers r ON b.retailer_id = r.retailer_id GROUP BY r.segment"),
    ("2026 mein har mahine kitni receipts aayi aur total kitne paise aaye?",
     "SELECT EXTRACT(MONTH FROM receipt_date) AS month, COUNT(*) AS n, ROUND(SUM(receipt_amount), 2) AS total FROM receipts WHERE EXTRACT(YEAR FROM receipt_date) = 2026 GROUP BY 1 ORDER BY 1"),
    ("Which district has the highest total booking amount?",
     "SELECT d.district_name, SUM(b.booking_amount) AS total FROM bookings b JOIN retailers r ON b.retailer_id = r.retailer_id JOIN districts d ON r.district_id = d.district_id GROUP BY d.district_name ORDER BY total DESC LIMIT 1"),
    ("Chiffon Embroidered ki total kitne meter booking hui hai?",
     "SELECT SUM(b.meters) AS total_meters FROM bookings b JOIN fabrics f ON b.fabric_id = f.fabric_id WHERE f.fabric_name = 'Chiffon Embroidered'"),
    ("How many different fabrics have kids segment retailers booked?",
     "SELECT COUNT(DISTINCT b.fabric_id) AS n FROM bookings b JOIN retailers r ON b.retailer_id = r.retailer_id WHERE r.segment = 'kids'"),
    ("Punjab mein cheque se total kitni raqam aayi?",
     "SELECT SUM(rc.receipt_amount) AS total FROM receipts rc JOIN retailers r ON rc.retailer_id = r.retailer_id JOIN districts d ON r.district_id = d.district_id WHERE d.province = 'Punjab' AND rc.mode = 'cheque'"),
    ("List retailers whose credit cap is above 5 lakh rupees.",
     "SELECT retailer_name, credit_cap FROM retailers WHERE credit_cap > 500000"),
    ("What was the total booking amount in the first quarter of 2026?",
     "SELECT SUM(booking_amount) AS total FROM bookings WHERE booking_date BETWEEN DATE '2026-01-01' AND DATE '2026-03-31'"),
    ("Lahore aur Karachi ki total bookings ka muqabla karo",
     "SELECT d.district_name, SUM(b.booking_amount) AS total FROM bookings b JOIN retailers r ON b.retailer_id = r.retailer_id JOIN districts d ON r.district_id = d.district_id WHERE d.district_name IN ('Lahore', 'Karachi') GROUP BY d.district_name"),
    ("How many retailers started working with us in 2024?",
     "SELECT COUNT(*) AS n FROM retailers WHERE EXTRACT(YEAR FROM start_date) = 2024"),
    ("sab se purana retailer kaun sa hai?",
     "SELECT retailer_name, start_date FROM retailers ORDER BY start_date ASC LIMIT 1"),
    ("What percentage of total booking amount came from the bridal segment?",
     "SELECT ROUND(100.0 * SUM(CASE WHEN r.segment = 'bridal' THEN b.booking_amount ELSE 0 END) / SUM(b.booking_amount), 2) AS pct FROM bookings b JOIN retailers r ON b.retailer_id = r.retailer_id"),
    ("Silk type ke kitne fabrics hain?",
     "SELECT COUNT(*) AS n FROM fabrics WHERE fabric_type = 'Silk'"),
    ("Average receipt amount for each payment mode?",
     "SELECT mode, ROUND(AVG(receipt_amount), 2) AS avg_amount FROM receipts GROUP BY mode"),
    ("Top 3 districts by number of bookings",
     "SELECT d.district_name, COUNT(*) AS n FROM bookings b JOIN retailers r ON b.retailer_id = r.retailer_id JOIN districts d ON r.district_id = d.district_id GROUP BY d.district_name ORDER BY n DESC LIMIT 3"),
    ("saal ke hisaab se total booking amount dikhao",
     "SELECT EXTRACT(YEAR FROM booking_date) AS year, SUM(booking_amount) AS total FROM bookings GROUP BY 1 ORDER BY 1"),
    ("Velvet ka rate per meter kya hai?",
     "SELECT rate_per_meter FROM fabrics WHERE fabric_name = 'Velvet'"),
    ("kis retailer ka udhaar sab se zyada hai?",
     "WITH s AS (SELECT retailer_id AS pid, SUM(booking_amount) AS sales FROM bookings GROUP BY 1), y AS (SELECT retailer_id AS pid, SUM(receipt_amount) AS paid FROM receipts GROUP BY 1) SELECT r.retailer_name, ROUND(s.sales - COALESCE(y.paid, 0), 2) AS outstanding FROM retailers r JOIN s ON s.pid = r.retailer_id LEFT JOIN y ON y.pid = r.retailer_id ORDER BY outstanding DESC LIMIT 1"),
    ("Show the number of receipts per province.",
     "SELECT d.province, COUNT(*) AS n FROM receipts rc JOIN retailers r ON rc.retailer_id = r.retailer_id JOIN districts d ON r.district_id = d.district_id GROUP BY d.province"),
    ("Hyderabad mein bridal segment ke kitne retailers hain?",
     "SELECT COUNT(*) AS n FROM retailers r JOIN districts d ON r.district_id = d.district_id WHERE d.district_name = 'Hyderabad' AND r.segment = 'bridal'"),
    ("How many meters of Lawn type fabric were booked from April to June 2026?",
     "SELECT SUM(b.meters) AS total_meters FROM bookings b JOIN fabrics f ON b.fabric_id = f.fabric_id WHERE f.fabric_type = 'Lawn' AND b.booking_date BETWEEN DATE '2026-04-01' AND DATE '2026-06-30'"),
    ("JazzCash aur Easypaisa dono mila kar kitni wasooli hui?",
     "SELECT SUM(receipt_amount) AS total FROM receipts WHERE mode IN ('jazzcash', 'easypaisa')"),
    ("Which retailers have booked more than 5000 meters in total?",
     "SELECT r.retailer_name, SUM(b.meters) AS total_meters FROM bookings b JOIN retailers r ON b.retailer_id = r.retailer_id GROUP BY r.retailer_name HAVING SUM(b.meters) > 5000"),
    ("kids segment ka average booking amount 2025 mein kitna tha?",
     "SELECT ROUND(AVG(b.booking_amount), 2) AS avg_amount FROM bookings b JOIN retailers r ON b.retailer_id = r.retailer_id WHERE r.segment = 'kids' AND EXTRACT(YEAR FROM b.booking_date) = 2025"),
    ("What is the most expensive fabric per meter?",
     "SELECT fabric_name, rate_per_meter FROM fabrics ORDER BY rate_per_meter DESC LIMIT 1"),
    ("Multan ke retailers ki last booking kab hui thi?",
     "SELECT MAX(b.booking_date) AS last_booking FROM bookings b JOIN retailers r ON b.retailer_id = r.retailer_id JOIN districts d ON r.district_id = d.district_id WHERE d.district_name = 'Multan'"),
    ("Number of bookings and total meters for each fabric type",
     "SELECT f.fabric_type, COUNT(*) AS n, SUM(b.meters) AS total_meters FROM bookings b JOIN fabrics f ON b.fabric_id = f.fabric_id GROUP BY f.fabric_type"),
    ("kitne retailers ki receipts unki bookings ke 50% se kam hain?",
     "WITH s AS (SELECT retailer_id AS pid, SUM(booking_amount) AS sales FROM bookings GROUP BY 1), y AS (SELECT retailer_id AS pid, SUM(receipt_amount) AS paid FROM receipts GROUP BY 1) SELECT COUNT(*) AS n FROM s LEFT JOIN y ON s.pid = y.pid WHERE COALESCE(y.paid, 0) < 0.5 * s.sales"),
]

hw, tdb = [], test_dbs[0]
print("\nChecking hand-written test questions...")
for q, sql in HANDWRITTEN:
    rows, err = run_sql(CONS[tdb], sql)
    if err: print(f"  ERROR  {q}\n         {err}"); continue
    if not rows or all(v is None for row in rows for v in row): print(f"  EMPTY  {q}"); continue
    if has_tie(CONS[tdb], sql): print(f"  TIE    {q}  (rephrase or change LIMIT)"); continue
    lang = "ur" if re.search(r"\b(ka|ki|ke|mein|kitn|kis|kin|hai|se)\b", q.lower()) else "en"
    hw.append(make_record("test_handwritten", tdb, "duckdb", DBMETA[tdb]["path"], lang, "HW", q, sql,
                          DBMETA[tdb]["schema"], DBMETA[tdb]["glossary"]))
print(f"  {len(hw)}/{len(HANDWRITTEN)} hand-written questions valid")

# ---- optional Spider (English, real-world schemas) ----
spider_train, spider_dev = [], []
hits = glob.glob("/kaggle/input/**/train_spider.json", recursive=True)
if hits:
    root = os.path.dirname(hits[0]); print(f"\nSpider found at {root}")
    try:
        _base = duckdb.connect(); _base.execute("INSTALL sqlite; LOAD sqlite;")
        _sp = {}
        def spider_db(db_id):
            if db_id in _sp: return _sp[db_id]
            src = glob.glob(f"{root}/**/database/{db_id}/{db_id}.sqlite", recursive=True)
            if not src: _sp[db_id] = None; return None
            dst = f"{OUT}/spider_dbs/{db_id}.sqlite"
            if not os.path.exists(dst): shutil.copy(src[0], dst)
            try:
                con = duckdb.connect(); con.execute("LOAD sqlite;")
                con.execute(f"ATTACH '{dst}' AS sp (TYPE sqlite, READ_ONLY)"); con.execute("USE sp")
                sc = sqlite3.connect(dst)
                ddl = ";\n".join(" ".join(x[0].split()) for x in sc.execute(
                    "SELECT sql FROM sqlite_master WHERE type='table' AND sql IS NOT NULL AND name NOT LIKE 'sqlite_%'")) + ";"
                sc.close(); _sp[db_id] = (con, ddl, dst)
            except Exception:
                _sp[db_id] = None
            return _sp[db_id]
        def spider_split(fname, n, split, out):
            items = json.load(open(os.path.join(root, fname)))
            random.Random(SEED).shuffle(items)
            for it in items:
                if len(out) >= n: break
                h = spider_db(it["db_id"])
                if not h: continue
                sql = " ".join(it["query"].split())
                rows, err = run_sql(h[0], sql)
                if err or not rows: continue
                out.append(make_record(split, it["db_id"], "duckdb_sqlite", h[2], "en", "spider",
                                       it["question"], sql, h[1], None))
        spider_split("train_spider.json", SPIDER_TRAIN_N, "train", spider_train)
        spider_split("dev.json", SPIDER_DEV_N, "spider_dev", spider_dev)
    except Exception as e:
        print(f"  Spider skipped: {e}")
else:
    print("\nNo Spider input found — continuing with synthetic data only.")

# ---------- NEW: general text-to-SQL data when Spider isn't attached ----------
# b-mc2/sql-create-context = Spider + WikiSQL questions with CREATE TABLE context.
# Every pair is checked in DuckDB (tables created empty, query must parse + bind).
GENERAL_TRAIN_N, GENERAL_VAL_N = 1200, 100
general_train, general_val = [], []
if not spider_train:
    try:
        from datasets import load_dataset
        sc = load_dataset("b-mc2/sql-create-context", split="train")
        def _dq_fix(s): return re.sub(r'"([^"]*)"', lambda m: "'" + m.group(1).replace("'", "''") + "'", s)
        def _check(ctx, sql):
            con = duckdb.connect()
            try:
                for stmt in ctx.split(";"):
                    if stmt.strip(): con.execute(stmt)
            except Exception: con.close(); return None
            for q in (sql, _dq_fix(sql)):
                try: con.execute(q).fetchall(); con.close(); return q
                except Exception: pass
            con.close(); return None
        rg = random.Random(SEED + 7)
        spider_part = list(range(0, 7000)); wiki_part = list(range(7000, len(sc)))
        rg.shuffle(spider_part); rg.shuffle(wiki_part)
        need = GENERAL_TRAIN_N + GENERAL_VAL_N
        order = spider_part[:int(need * 0.65 * 1.4)] + wiki_part[:int(need * 0.35 * 1.4)]
        rg.shuffle(order)
        picked = []
        for i in order:
            if len(picked) >= need: break
            it = sc[i]
            sql = _check(it["context"], " ".join(it["answer"].split()))
            if not sql: continue
            ddl = ";\n".join(s.strip() for s in it["context"].split(";") if s.strip()) + ";"
            picked.append((it["question"].strip(), sql, ddl))
        for k, (q, sql, ddl) in enumerate(picked):
            rec = make_record("train" if k >= GENERAL_VAL_N else "val", "general", "none", "", "en", "general", q, sql, ddl, None)
            (general_val if k < GENERAL_VAL_N else general_train).append(rec)
        print(f"\nGeneral SQL data (sql-create-context, DuckDB-checked): train={len(general_train)} val={len(general_val)}")
    except Exception as e:
        print(f"\nGeneral data skipped ({e}). Attach Spider or turn Internet ON.")

# ---- write everything ----
train_all = train + spider_train + general_train
val = val + general_val
random.Random(SEED).shuffle(train_all)
print("\nWriting files:")
write_jsonl("train.jsonl", train_all)
write_jsonl("val.jsonl", val)
write_jsonl("test_unseen_db.jsonl", test_db)
write_jsonl("test_unseen_template.jsonl", test_tpl)
write_jsonl("test_handwritten.jsonl", hw)
if spider_dev: write_jsonl("spider_dev.jsonl", spider_dev)

meta = {k: dict(path=v["path"], split=v["split"], schema=v["schema"], glossary=v["glossary"]) for k, v in DBMETA.items()}
json.dump(dict(system=SYSTEM, dbs=meta, holdout_templates=sorted(HOLDOUT_TEMPLATES)),
          open(f"{OUT}/data/meta.json", "w"), indent=2, ensure_ascii=False)
for c in CONS.values(): c.close()

# ---- summary ----
print("\nTrain language mix:", Counter(x["lang"] for x in train_all))
print("Train sources:", Counter(x["template"] if x["template"] in ("spider", "general") else "synthetic" for x in train_all))
print("Val sources:", Counter(x["template"] for x in val))
print("Train per template (synthetic):", dict(sorted(Counter(x["template"] for x in train).items())))
print("\nSample training examples:")
for x in random.Random(1).sample(train, 4):
    print(f"  [{x['db_id']} | {x['lang']}] {x['question']}\n    → {x['gold_sql']}\n")
print("Demo CSVs:", sorted(os.listdir(f"{OUT}/csv/textile_wholesale")))
print("Done. Output in", OUT)
# ######################## PART 2 — EVAL MODULE + BASELINES ON GPU 1 ########################
import glob, time
D = f"{OUT}/data"
os.makedirs(f"{OUT}/results", exist_ok=True); os.makedirs(f"{OUT}/logs", exist_ok=True)
EVAL_CODE = r'''
import json, re, time, threading, datetime, decimal, argparse, os
from collections import Counter, defaultdict
import duckdb

_CONS = {}
def get_con(rec):
    key = rec["db_path"]
    if key not in _CONS:
        if rec["engine"] == "duckdb":
            _CONS[key] = duckdb.connect(key, read_only=True)
        else:
            con = duckdb.connect(); con.execute("INSTALL sqlite; LOAD sqlite;")
            con.execute(f"ATTACH '{key}' AS sp (TYPE sqlite, READ_ONLY)"); con.execute("USE sp")
            _CONS[key] = con
    return _CONS[key]

def run(con, sql, timeout=10):
    t = threading.Timer(timeout, con.interrupt); t.start()
    try: return con.execute(sql).fetchall(), None
    except Exception as e: return None, str(e)[:200]
    finally: t.cancel()

def extract_sql(text):
    text = re.sub(r"<think>.*?</think>", "", text or "", flags=re.S)
    m = re.search(r"```(?:sql)?\s*(.*?)```", text, flags=re.S | re.I)
    if m: text = m.group(1)
    m = re.search(r"\b(WITH|SELECT)\b", text, flags=re.I)
    if m: text = text[m.start():]
    return " ".join(text.split(";")[0].split())

def nv(v):
    if v is None or isinstance(v, bool): return v
    if isinstance(v, (int, float, decimal.Decimal)): return round(float(v), 2)
    if isinstance(v, (datetime.date, datetime.datetime)): return v.isoformat()[:10]
    return str(v).strip()
sk = lambda x: (x is None, str(x))

def same_rows(g, p):
    return Counter(tuple(nv(v) for v in r) for r in g) == Counter(tuple(nv(v) for v in r) for r in p)

def lenient(g, p):
    # every gold column appears (as a value multiset) among predicted columns; extra columns allowed
    if not g or not p or len(g) != len(p): return False
    gc = [sorted((nv(r[i]) for r in g), key=sk) for i in range(len(g[0]))]
    pc = [sorted((nv(r[i]) for r in p), key=sk) for i in range(len(p[0]))]
    used = set()
    for col in gc:
        hit = next((j for j, c in enumerate(pc) if j not in used and c == col), None)
        if hit is None: return False
        used.add(hit)
    return True

def hf_generate_fn(model, tok, max_new_tokens=256):
    import torch
    tok.padding_side = "left"
    def gen(msg_list):
        prompts = [tok.apply_chat_template(m, tokenize=False, add_generation_prompt=True, enable_thinking=False) for m in msg_list]
        enc = tok(prompts, return_tensors="pt", padding=True, add_special_tokens=False).to(model.device)
        with torch.no_grad():
            out = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False,
                                 temperature=None, top_p=None, top_k=None, pad_token_id=tok.pad_token_id)
        return tok.batch_decode(out[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
    return gen

def openai_generate_fn(base_url, model="local", max_tokens=256):
    # for llama-server / Ollama (GGUF evaluation later)
    import urllib.request
    def gen(msg_list):
        outs = []
        for m in msg_list:
            body = json.dumps({"model": model, "messages": m, "temperature": 0, "max_tokens": max_tokens,
                               "chat_template_kwargs": {"enable_thinking": False}}).encode()
            req = urllib.request.Request(base_url.rstrip("/") + "/v1/chat/completions", data=body,
                                         headers={"Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=600) as r:
                outs.append(json.loads(r.read())["choices"][0]["message"]["content"])
        return outs
    return gen

def evaluate(generate_fn, files, out_dir, label, batch_size=16):
    os.makedirs(out_dir, exist_ok=True)
    summary = {}
    for f in files:
        name = os.path.basename(f).replace(".jsonl", "")
        recs = [json.loads(l) for l in open(f, encoding="utf-8")]
        if not recs: continue
        t0, raws = time.time(), []
        for i in range(0, len(recs), batch_size):
            raws += generate_fn([r["messages"][:2] for r in recs[i:i + batch_size]])
        secs = time.time() - t0
        agg, by_lang, rows = Counter(), defaultdict(Counter), []
        for r, raw in zip(recs, raws):
            sql = extract_sql(raw); con = get_con(r)
            gold, _ = run(con, r["gold_sql"])
            if re.match(r"^\s*(SELECT|WITH)\b", sql, re.I): pred, err = run(con, sql)
            else: pred, err = None, "not a SELECT/WITH query"
            valid = err is None
            ex = bool(valid and gold is not None and same_rows(gold, pred))
            exl = bool(valid and gold is not None and (ex or lenient(gold, pred)))
            for c in (agg, by_lang[r["lang"]]):
                c["n"] += 1; c["valid"] += valid; c["ex"] += ex; c["ex_lenient"] += exl
            rows.append(dict(question=r["question"], lang=r["lang"], template=r["template"], db_id=r["db_id"],
                             gold_sql=r["gold_sql"], pred_sql=sql, raw=raw, valid=valid, error=err,
                             ex=ex, ex_lenient=exl))
        pct = lambda c, k: round(100 * c[k] / max(c["n"], 1), 1)
        summary[name] = dict(n=agg["n"], valid_pct=pct(agg, "valid"), ex_pct=pct(agg, "ex"),
                             ex_lenient_pct=pct(agg, "ex_lenient"), secs=round(secs, 1),
                             by_lang={k: dict(n=v["n"], ex_pct=pct(v, "ex")) for k, v in by_lang.items()})
        with open(f"{out_dir}/{label}__{name}.jsonl", "w", encoding="utf-8") as fo:
            for x in rows: fo.write(json.dumps(x, ensure_ascii=False, default=str) + "\n")
        print(f"[{label}] {name:<24} n={agg['n']:<4} valid={summary[name]['valid_pct']:>5}%  "
              f"EX={summary[name]['ex_pct']:>5}%  EX-lenient={summary[name]['ex_lenient_pct']:>5}%  ({secs:.0f}s)", flush=True)
    json.dump(summary, open(f"{out_dir}/{label}__summary.json", "w"), indent=2)
    return summary

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True); ap.add_argument("--adapter", default=None)
    ap.add_argument("--label", required=True); ap.add_argument("--files", nargs="+", required=True)
    ap.add_argument("--out_dir", required=True); ap.add_argument("--batch", type=int, default=16)
    a = ap.parse_args()
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(a.model)
    model = AutoModelForCausalLM.from_pretrained(a.model, torch_dtype=torch.float16, device_map="cuda:0")
    if a.adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, a.adapter)
    model.eval()
    evaluate(hf_generate_fn(model, tok), a.files, a.out_dir, a.label, a.batch)
'''
open(f"{OUT}/ducktalk_eval.py", "w").write(EVAL_CODE)

TEST_FILES = [f"{D}/{f}" for f in ["test_unseen_db.jsonl", "test_unseen_template.jsonl",
                                    "test_handwritten.jsonl", "spider_dev.jsonl"] if os.path.exists(f"{D}/{f}")]
files_arg = " ".join(TEST_FILES)
def eval_cmd(model, label, batch, adapter=None):
    ad = f" --adapter {adapter}" if adapter else ""
    return (f"CUDA_VISIBLE_DEVICES=1 python {OUT}/ducktalk_eval.py --model {model}{ad} --label {label} "
            f"--files {files_arg} --out_dir {OUT}/results --batch {batch} > {OUT}/logs/{label}.log 2>&1")
# the hand-written test changed (9 → 38 questions), so re-score the baselines and the old 1.7B adapter
jobs = [eval_cmd("Qwen/Qwen3-1.7B", "base_1.7b", 16), eval_cmd("Qwen/Qwen3-4B", "base_4b", 8)]
if os.path.exists(f"{OUT}/lora_ft_1.7b_v1/adapter_config.json"):
    jobs.append(eval_cmd("Qwen/Qwen3-1.7B", "ft_1.7b_v1", 16, adapter=f"{OUT}/lora_ft_1.7b_v1"))
bg = subprocess.Popen(["bash", "-c", " ; ".join(jobs)])
print(f"\nBaselines running on GPU 1 in the background (logs in {OUT}/logs).")

# ######################## PART 3 — FINE-TUNE (fresh model, GPU 0) ########################
from unsloth import FastLanguageModel
import torch, inspect
from datasets import Dataset
from transformers import Trainer, TrainingArguments, DataCollatorForSeq2Seq, EarlyStoppingCallback

model, tok = FastLanguageModel.from_pretrained(BASE, max_seq_length=MAX_LEN, dtype=None, load_in_4bit=False)
model = FastLanguageModel.get_peft_model(
    model, r=16, lora_alpha=32, lora_dropout=0, bias="none",
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    use_gradient_checkpointing="unsloth", random_state=42)
# safety: LoRA B matrices start at zero — if not, this model was already trained
assert all(float(p.detach().abs().sum()) == 0 for n, p in model.named_parameters() if "lora_B" in n), \
    "LoRA weights are not fresh — restart the kernel."

tok.padding_side = "right"
bad_prefix = 0
def encode(ex):
    global bad_prefix
    prompt = tok.apply_chat_template(ex["messages"][:2], tokenize=False, add_generation_prompt=True, enable_thinking=False)
    full = prompt + ex["messages"][2]["content"] + "<|im_end|>"
    p_ids = tok(prompt, add_special_tokens=False)["input_ids"]
    f_ids = tok(full, add_special_tokens=False)["input_ids"]
    if f_ids[:len(p_ids)] != p_ids: bad_prefix += 1
    return dict(input_ids=f_ids, attention_mask=[1] * len(f_ids), labels=[-100] * len(p_ids) + f_ids[len(p_ids):])

def load(name):
    recs = [json.loads(l) for l in open(f"{D}/{name}", encoding="utf-8")]
    ds = Dataset.from_list([{"messages": r["messages"]} for r in recs]).map(encode, remove_columns=["messages"])
    return ds.filter(lambda x: len(x["input_ids"]) <= MAX_LEN)

train_ds, val_ds = load("train.jsonl"), load("val.jsonl")
lens = [len(x) for x in train_ds["input_ids"]]
print(f"train={len(train_ds)} val={len(val_ds)} | tokens: mean={sum(lens)/len(lens):.0f} max={max(lens)} | prefix mismatches={bad_prefix}")

bf16 = torch.cuda.is_bf16_supported()   # False on T4 → fp16
wanted = dict(
    output_dir=f"{OUT}/ckpt_{RUN}", per_device_train_batch_size=4, gradient_accumulation_steps=4,
    num_train_epochs=1, learning_rate=1e-4, lr_scheduler_type="cosine", warmup_steps=10,
    weight_decay=0.01, logging_steps=10, eval_strategy="steps", eval_steps=20,
    save_strategy="steps", save_steps=20, save_total_limit=2,
    load_best_model_at_end=True, metric_for_best_model="eval_loss", greater_is_better=False,
    per_device_eval_batch_size=8, fp16=not bf16, bf16=bf16, optim="adamw_torch", report_to="none", seed=42)
accepted = set(inspect.signature(TrainingArguments.__init__).parameters)
dropped = [k for k in wanted if k not in accepted]
if dropped: print("Dropped unsupported args:", dropped)
args = TrainingArguments(**{k: v for k, v in wanted.items() if k in accepted})

trainer = Trainer(model=model, args=args, train_dataset=train_ds, eval_dataset=val_ds,
                  data_collator=DataCollatorForSeq2Seq(tok, padding=True, label_pad_token_id=-100),
                  callbacks=[EarlyStoppingCallback(early_stopping_patience=3)])
stats = trainer.train()
print(stats)

# loss table — val is now OUT-of-distribution, so if eval_loss goes up while train loss goes down, that's overfitting
hist = trainer.state.log_history
tr = {h["step"]: h["loss"] for h in hist if "loss" in h}
ev = {h["step"]: h["eval_loss"] for h in hist if "eval_loss" in h}
print("\nstep   train_loss   val_loss")
for s in sorted(ev): print(f"{s:>4}   {tr.get(s, float('nan')):>10.4f}   {ev[s]:>8.4f}")
print("best checkpoint:", trainer.state.best_model_checkpoint, "| best val loss:", trainer.state.best_metric)

model.save_pretrained(f"{OUT}/lora_{RUN}"); tok.save_pretrained(f"{OUT}/lora_{RUN}")
json.dump(hist, open(f"{OUT}/results/{RUN}__train_log.json", "w"), indent=2)
print("Adapter saved to", f"{OUT}/lora_{RUN}")

# ######################## PART 4 — EVALUATE + COMPARE ########################
sys.path.insert(0, OUT)
import importlib, ducktalk_eval as E
importlib.reload(E)
FastLanguageModel.for_inference(model)
model.generation_config.max_length = None
E.evaluate(E.hf_generate_fn(model, tok), TEST_FILES, f"{OUT}/results", RUN, batch_size=8)

print("\nWaiting for background baselines to finish...")
bg.wait()
rows = []
for f in sorted(glob.glob(f"{OUT}/results/*__summary.json")):
    label = os.path.basename(f).split("__")[0]
    for test, s in json.load(open(f)).items():
        rows.append(dict(model=label, test=test, n=s["n"], valid=s["valid_pct"], EX=s["ex_pct"],
                         EX_en=s["by_lang"].get("en", {}).get("ex_pct"), EX_ur=s["by_lang"].get("ur", {}).get("ex_pct")))
df = pd.DataFrame(rows)
print("\n=== Execution accuracy (EX %) ===")
print(df.pivot_table(index="model", columns="test", values="EX").round(1))
print("\n=== Roman Urdu EX % ===")
print(df.pivot_table(index="model", columns="test", values="EX_ur").round(1))

# a few failures to look at
fails = [json.loads(l) for l in open(f"{OUT}/results/{RUN}__test_unseen_template.jsonl", encoding="utf-8")]
fails = [x for x in fails if not x["ex"]][:5]
print(f"\n=== {RUN}: sample failures on unseen question types ===")
for x in fails:
    print(f"[{x['template']} | {x['lang']}] {x['question']}\n  gold: {x['gold_sql']}\n  pred: {x['pred_sql']}\n  err : {x['error']}\n")
