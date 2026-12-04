import json, re, time
from pathlib import Path
from typing import Literal, Optional

import pandas as pd
from pydantic import BaseModel, Field
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.tools import tool
from langchain_groq import ChatGroq
from langgraph.checkpoint.memory import MemorySaver

BASE = Path(__file__).parent
rates = pd.read_csv(BASE / "rate_list.csv")
policy = (BASE / "shop_policy.txt").read_text(encoding="utf-8")
SHOP = ("Nature's Fresh Organic Store (NFOS), Malik Faujdar Plaza, D-13, Islamabad. It sells cold-pressed oils "
        "made in store, desi ghee, honey, rice, dry fruits, seeds, spices and herbal hair and body care products.")

SIZE_RE = re.compile(r"(\d+(?:\.\d+)?)\s*(ml|l|ltr|litre|liter|kg|g|gm|gram)\b", re.I)
UNIT = {"ml": ("ml", 1), "l": ("ml", 1000), "ltr": ("ml", 1000), "litre": ("ml", 1000), "liter": ("ml", 1000),
        "g": ("g", 1), "gm": ("g", 1), "gram": ("g", 1), "kg": ("g", 1000)}

def parse_size(text):
    m = SIZE_RE.search(str(text))
    if not m:
        return None
    unit, factor = UNIT[m.group(2).lower()]
    return float(m.group(1)) * factor, unit

def _rows_for(product):
    words = [w for w in re.findall(r"[a-z]+", product.lower()) if w not in {"oil", "the", "ka", "ki", "ke"}]
    if not words:
        return rates.iloc[0:0]
    hay = (rates["name"].astype(str) + " " + rates["aliases"].fillna("").astype(str)).str.lower()
    rows = rates[hay.apply(lambda s: all(w in s for w in words))]
    return rows if len(rows) else rates[hay.apply(lambda s: any(w in s for w in words))]

@tool
def lookup_product(product: str, size: str = "") -> str:
    """Find NFOS products by name (English or alias like 'arandi') and optional size such as '1 litre' or '60 ml'.
    Returns matching items with product_id, name, size, price in PKR and stock status."""
    rows = _rows_for(product)
    if not len(rows):
        return json.dumps({"found": False, "reason": "No product with this name in the rate list."})
    want = parse_size(size) if size else parse_size(product)
    if want is not None:
        qty, unit = want
        sized = rows[(rows["base_unit"].astype(str).str.lower() == unit) & ((rows["base_qty"] - qty).abs() < 1e-6)]
        if not len(sized):
            sizes = ", ".join(rows["size"].astype(str).unique())
            return json.dumps({"found": False, "reason": f"This size is not in the rate list. Available sizes: {sizes}"})
        rows = sized
    items = rows[["product_id", "name", "size", "price_pkr", "in_stock"]].head(8).to_dict("records")
    return json.dumps({"found": True, "items": items})

@tool
def delivery_charge(city_area: str, order_total_pkr: float) -> str:
    """Delivery charge in PKR from the NFOS policy. city_area is 'inside' (Islamabad) or 'outside' (other cities).
    Orders above Rs 5,000 get free delivery."""
    if order_total_pkr > 5000:
        return f"Free delivery: order total Rs {order_total_pkr:,.0f} is above Rs 5,000."
    fee = {"inside": 200, "outside": 350}.get(city_area.strip().lower())
    if fee is None:
        return "Unknown area: use 'inside' or 'outside'."
    return f"Delivery charge: Rs {fee}."

ORDERS_DB = {
    "NF1001": {"items": "Onion Seed Oil 60 ML x2", "status": "Delivered", "city": "Islamabad", "payment": "Cash on delivery"},
    "NF1002": {"items": "Castor Oil 110 ML x1", "status": "In transit", "city": "Rawalpindi", "payment": "Easypaisa"},
    "NF1003": {"items": "Castor Oil 60 ML x3", "status": "Cancelled", "city": "Lahore", "payment": "Bank transfer"},
}

@tool
def check_order_status(order_id: str) -> str:
    """Look up an NFOS order by its ID, for example NF1002. Returns items, status, city and payment method."""
    oid = order_id.strip().upper().replace(" ", "")
    order = ORDERS_DB.get(oid)
    if not order:
        return json.dumps({"found": False, "reason": f"Order {order_id} not found. Ask the customer to check the ID."})
    return json.dumps({"found": True, "order_id": oid, **order})

TOOLS = [lookup_product, delivery_charge, check_order_status]

CATEGORY_GUIDE = (
    "Categories:\n"
    "- Product: price, size, availability, stock, ingredients or how to use a product\n"
    "- Delivery: delivery charges, delivery time, delivery area, order status or tracking\n"
    "- Refund: return, exchange, refund, damaged or wrong item received\n"
    "- Payment: cash on delivery, bank transfer, payment problems\n"
    "- Other: praise, thanks, feedback with no question, or anything else"
)

class TicketAnalysis(BaseModel):
    category: Literal["Product", "Delivery", "Refund", "Payment", "Other"]
    sentiment: Literal["Positive", "Neutral", "Negative"]
    urgency_score: int = Field(ge=1, le=5, description="1 = low, 5 = very urgent")
    language: Literal["English", "Urdu", "Roman Urdu"]
    product_mentioned: Optional[str] = Field(default=None, description="Product name if mentioned, else null")
    summary: str = Field(description="One short sentence in English")

ANALYSIS_PROMPT = ChatPromptTemplate.from_messages([
    ("system",
     "You analyze customer messages for NFOS, an online natural oils shop in Islamabad. "
     "You analyze customer messages for " + SHOP + " "
     "Messages may be in English, Urdu or Roman Urdu. "
     "Roman Urdu means Urdu written in English letters, for example 'Mera order kab aayega'. "
     "Use 'Urdu' only when the message is written in Urdu script.\n" + CATEGORY_GUIDE + "\n"
     "Urgency: 5 = angry customer or time-critical problem, 3 = normal issue, 1 = general question or praise."),
    ("human", "{ticket_content}"),
])

SYSTEM = f"""You are the customer support assistant of NFOS, an online natural oils shop in Islamabad.
Rules:
1. For any price, size or stock question, call lookup_product. Never guess prices.
2. For delivery charges, call delivery_charge. Islamabad is 'inside'; other cities are 'outside'.
   If you need the order total, use the prices from lookup_product, or ask the customer.
3. For order status, call check_order_status. If the customer has not given an order ID, ask for it.
4. For returns, refunds and payment methods, use only the shop policy below.
5. Reply in the customer's language. Roman Urdu means Urdu written in English letters,
   like 'Aap ka order kal pohanch jayega'. Never use Urdu script unless the customer wrote in Urdu script.
6. Keep replies under 80 words. If a tool says not found, tell the customer honestly.

Shop policy:
{policy}"""

def build(model_name: str = "openai/gpt-oss-20b"):
    model = ChatGroq(model=model_name, temperature=0, max_retries=2)
    analysis_chain = (ANALYSIS_PROMPT | model.with_structured_output(TicketAnalysis)).with_retry(stop_after_attempt=3)
    try:
        from langchain.agents import create_agent
        agent = create_agent(model, tools=TOOLS, system_prompt=SYSTEM, checkpointer=MemorySaver())
    except ImportError:
        from langgraph.prebuilt import create_react_agent
        agent = create_react_agent(model, TOOLS, prompt=SYSTEM, checkpointer=MemorySaver())
    return analysis_chain, agent

def answer(agent, question: str, thread_id: str, tries: int = 2):
    for attempt in range(tries):
        try:
            res = agent.invoke({"messages": [{"role": "user", "content": question}]},
                               config={"configurable": {"thread_id": thread_id}})
            msgs = res["messages"]
            last_h = max(i for i, m in enumerate(msgs) if m.type == "human")
            used = {tc["name"] for m in msgs[last_h + 1:] for tc in (getattr(m, "tool_calls", None) or [])}
            return msgs[-1].content, sorted(used)
        except Exception:
            if attempt == tries - 1:
                raise
            time.sleep(2)
