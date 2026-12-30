"""Prompt text. The system prompt and message layout must match what the model was fine-tuned on."""

SYSTEM = (
    "You are DuckTalk, an offline assistant that turns business questions written in English or Roman Urdu "
    "into one DuckDB SQL query. Use only the tables and columns in the schema. "
    "Reply with the SQL query only, no explanation."
)

# Exact schema text the model was tested on for the bundled demo data (textile wholesale).
DEMO_SCHEMA = """CREATE TABLE districts (
  district_id INTEGER PRIMARY KEY,
  district_name VARCHAR,  -- e.g. Karachi, Lahore, Islamabad, Rawalpindi, Faisalabad, Multan, Peshawar, Quetta, Hyderabad, Sialkot, Gujranwala, Sukkur
  province VARCHAR  -- one of: Balochistan, Islamabad Capital Territory, Khyber Pakhtunkhwa, Punjab, Sindh
);
CREATE TABLE retailers (
  retailer_id INTEGER PRIMARY KEY,
  retailer_name VARCHAR,
  district_id INTEGER REFERENCES districts(district_id),
  segment VARCHAR,  -- one of: bridal, casual, kids
  credit_cap DOUBLE,
  start_date DATE
);
CREATE TABLE fabrics (
  fabric_id INTEGER PRIMARY KEY,
  fabric_name VARCHAR,
  fabric_type VARCHAR,  -- one of: Lawn, Cotton, Khaddar, Linen, Wool Blend, Chiffon, Silk, Velvet, Net, Blended
  rate_per_meter DOUBLE
);
CREATE TABLE bookings (
  booking_id INTEGER PRIMARY KEY,
  retailer_id INTEGER REFERENCES retailers(retailer_id),
  fabric_id INTEGER REFERENCES fabrics(fabric_id),
  meters INTEGER,
  booking_amount DOUBLE,
  booking_date DATE
);
CREATE TABLE receipts (
  receipt_id INTEGER PRIMARY KEY,
  retailer_id INTEGER REFERENCES retailers(retailer_id),
  receipt_amount DOUBLE,
  receipt_date DATE,
  mode VARCHAR  -- one of: cash, bank_transfer, jazzcash, easypaisa, cheque
);"""

DEMO_GLOSSARY = (
    "- sales amount = bookings.booking_amount; payments received = receipts.receipt_amount\n"
    "- outstanding balance (udhaar, baqi) = total sales amount minus total payments received, per retailer\n"
    "- recovery ratio (wasooli %) = 100 * total payments received / total sales amount\n"
    "- 'bikri' / 'sale' refers to bookings; 'wasooli' / 'payment' refers to receipts"
)

# Questions verified against the demo data (see results/ and tests/).
EXAMPLES = [
    "Karachi ke kis retailer ka recovery ratio 80% se kam hai?",
    "har mahine 2026 mein kitni bookings hui?",
    "JazzCash se total kitni wasooli hui?",
    "Which segment has the highest total booking amount?",
    "Top 5 retailers by total booking amount",
]


def build_user(schema: str, question: str, glossary: str = "") -> str:
    """User message in the fine-tuning format: ### Schema / ### Glossary (optional) / ### Question."""
    glossary = (glossary or "").strip()
    return (f"### Schema\n{schema}\n\n"
            + (f"### Glossary\n{glossary}\n\n" if glossary else "")
            + f"### Question\n{question.strip()}")


def build_messages(schema: str, question: str, glossary: str = "",
                   previous: tuple[str, str] | None = None) -> list[dict]:
    """Chat messages for one question. For a follow-up, `previous` is the (question, SQL) of the last answer and is replayed as
    an earlier turn, in the same format the model was fine-tuned on, so "aur Lahore?" can be read in context."""
    messages = [{"role": "system", "content": SYSTEM}]
    if previous:
        prev_question, prev_sql = previous
        messages += [{"role": "user", "content": build_user(schema, prev_question, glossary)},
                     {"role": "assistant", "content": prev_sql}]
        return messages + [{"role": "user", "content": f"### Question\n{question.strip()}"}]
    return messages + [{"role": "user", "content": build_user(schema, question, glossary)}]
