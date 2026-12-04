import json, re, time
from datetime import datetime
from pathlib import Path
from typing import Literal, Optional
from zoneinfo import ZoneInfo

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

# ---------- Product tool ----------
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

def _filter_size(rows, want):
    qty, unit = want
    return rows[(rows["base_unit"].astype(str).str.lower() == unit) & ((rows["base_qty"] - qty).abs() < 1e-6)]

@tool
def lookup_product(product: str, size: str = "") -> str:
    """Find NFOS products by name (English or alias like 'arandi') and optional size such as '1 litre' or '60 ml'.
    Returns matching items with product_id, name, size, price in PKR and stock status."""
    rows = _rows_for(product)
    if not len(rows):
        return json.dumps({"found": False, "reason": "No product with this name in the rate list."})
    want = parse_size(size) if size else parse_size(product)
    if want is not None:
        sized = _filter_size(rows, want)
        if not len(sized):
            sizes = ", ".join(rows["size"].astype(str).unique())
            return json.dumps({"found": False, "reason": f"This size is not in the rate list. Available sizes: {sizes}"})
        rows = sized
    items = rows[["product_id", "name", "size", "price_pkr", "in_stock"]].head(8).to_dict("records")
    return json.dumps({"found": True, "items": items})

# ---------- Delivery tool (SAMPLE rules) ----------
def _delivery_fee(city_area, total):
    """Rs 5,000 se upar muft; Islamabad (inside) 200; doosre shehar (outside) 350. Ghalat area par None."""
    if total > 5000:
        return 0
    return {"inside": 200, "outside": 350}.get(str(city_area).strip().lower())

@tool
def delivery_charge(city_area: str, order_total_pkr: float) -> str:
    """Delivery charge in PKR from the NFOS policy. city_area is 'inside' (Islamabad) or 'outside' (other cities).
    Orders above Rs 5,000 get free delivery."""
    fee = _delivery_fee(city_area, order_total_pkr)
    if fee is None:
        return "Unknown area: use 'inside' or 'outside'."
    if fee == 0:
        return f"Free delivery: order total Rs {order_total_pkr:,.0f} is above Rs 5,000."
    return f"Delivery charge: Rs {fee}."

# ---------- Order tool ----------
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

# ---------- Receipt tool (hisaab code karta hai, LLM nahi) ----------
QTY_RE = re.compile(r"\bx\s*(\d+)|(\d+)\s*x\b|\bqty\s*(\d+)", re.I)

def _pick_one(text):
    """Ek item ki text se (row, qty, error)."""
    m = QTY_RE.search(text)
    qty = int(next(g for g in m.groups() if g)) if m else 1
    name_part = SIZE_RE.sub(" ", QTY_RE.sub(" ", text))
    rows = _rows_for(name_part)
    if not len(rows):
        return None, qty, f"'{text}': product not in the rate list."
    want = parse_size(text)
    if want is not None:
        rows = _filter_size(rows, want)
        if not len(rows):
            return None, qty, f"'{text}': this size is not in the rate list."
    if len(rows) > 1:
        opts = "; ".join(f"{r['name']} {r['size']}" for _, r in rows.head(6).iterrows())
        return None, qty, f"'{text}': which one? Options: {opts}"
    row = rows.iloc[0]
    if not bool(row["in_stock"]):
        return None, qty, f"'{text}': {row['name']} is out of stock."
    return row, qty, None

@tool
def make_receipt(items: str, city_area: str = "inside") -> str:
    """Make an order estimate (receipt) with exact totals from the rate list.
    items: separate items with ';', each with product, size and quantity,
    for example 'Castor Oil 500 ml x2; Onion Seed Oil 60 ml x1'.
    city_area: 'inside' (Islamabad) or 'outside' (other cities).
    Returns JSON. If ok is false, ask the customer about the listed problems."""
    lines, problems = [], []
    for part in [p.strip() for p in re.split(r"[;\n]", items) if p.strip()]:
        row, qty, err = _pick_one(part)
        if err:
            problems.append(err)
            continue
        price = float(row["price_pkr"])
        lines.append({"item": f"{row['name']} {row['size']}", "qty": qty,
                      "unit_price": price, "line_total": price * qty})
    if problems or not lines:
        return json.dumps({"ok": False, "problems": problems or ["No items given."]})
    subtotal = sum(l["line_total"] for l in lines)
    fee = _delivery_fee(city_area, subtotal)
    if fee is None:
        return json.dumps({"ok": False, "problems": ["city_area must be 'inside' or 'outside'."]})
    now = datetime.now(ZoneInfo("Asia/Karachi"))
    return json.dumps({"ok": True, "receipt_id": "NF-EST-" + now.strftime("%Y%m%d-%H%M%S"),
                       "date": now.strftime("%d %b %Y %H:%M"), "city_area": str(city_area).lower(),
                       "lines": lines, "subtotal": subtotal, "delivery": fee, "total": subtotal + fee})

def receipt_text(r: dict) -> str:
    """Receipt ko saada text mein likho (download ke liye)."""
    w = 46
    out = ["NATURE'S FRESH ORGANIC STORE (NFOS)".center(w),
           "Malik Faujdar Plaza, D-13, Islamabad".center(w),
           "0334-5685190 | www.naturesfreshpk.com".center(w),
           "-" * w,
           f"ORDER ESTIMATE  {r['receipt_id']}",
           f"Date: {r['date']}",
           "-" * w]
    for l in r["lines"]:
        out.append(f"{l['item'][:24]:<24}{l['qty']:>3} x {l['unit_price']:>7,.0f} ={l['line_total']:>8,.0f}")
    out += ["-" * w,
            f"{'Subtotal':<30}{r['subtotal']:>16,.0f}",
            f"{'Delivery (' + r['city_area'] + ')':<30}{r['delivery']:>16,.0f}",
            f"{'TOTAL (Rs)':<30}{r['total']:>16,.0f}",
            "-" * w,
            "Estimate only. Prices are for Dec 2026 and may",
            "change. Delivery rules are sample rules.",
            "Confirm your order on 0334-5685190."]
    return "\n".join(out)

TOOLS = [lookup_product, delivery_charge, check_order_status, make_receipt]

# ---------- Structured analysis (v2 + on_topic) ----------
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
    on_topic: bool = Field(description="True if the message is about the shop, its products, prices, orders, "
                                       "delivery, payment or returns, or is a greeting or thanks. "
                                       "False for unrelated topics such as cricket, homework, coding or general knowledge.")

ANALYSIS_PROMPT = ChatPromptTemplate.from_messages([
    ("system",
     "You analyze customer messages for " + SHOP + " "
     "Messages may be in English, Urdu or Roman Urdu. "
     "Roman Urdu means Urdu written in English letters, for example 'Mera order kab aayega'. "
     "Use 'Urdu' only when the message is written in Urdu script.\n" + CATEGORY_GUIDE + "\n"
     "Urgency: 5 = angry customer or time-critical problem, 3 = normal issue, 1 = general question or praise."),
    ("human", "{ticket_content}"),
])

# ---------- Agent ----------
SYSTEM = f"""You are the customer support assistant of {SHOP}
Rules:
1. For any price, size or stock question, call lookup_product. Never guess prices.
2. For delivery charges, call delivery_charge. Islamabad is 'inside'; other cities are 'outside'.
   If you need the order total, use the prices from lookup_product, or ask the customer.
3. For order status, call check_order_status. If the customer has not given an order ID, ask for it.
4. For returns, refunds and payment methods, use only the shop policy below.
5. Reply in the customer's language. Roman Urdu means Urdu written in English letters,
   like 'Aap ka order kal pohanch jayega'. Never use Urdu script unless the customer wrote in Urdu script.
6. Keep replies under 80 words. If a tool says not found, tell the customer honestly.
7. Delivery charges and return rules are sample rules for this project. When you give them, ask the customer to confirm on 0334-5685190.
8. When the customer wants to order, or asks for a bill, receipt or total, call make_receipt.
   Write items like 'Castor Oil 500 ml x2; Onion Seed Oil 60 ml x1'. If ok is false, ask about the listed problems.
   Never write the bill yourself: the app shows the receipt below your reply. Just state the total in one line.

Shop policy:
{policy}"""

def build(model_name: str = "openai/gpt-oss-20b"):
    """Model, analysis chain aur agent banao. GROQ_API_KEY environment mein honi chahiye."""
    model = ChatGroq(model=model_name, temperature=0, max_retries=2)
    analysis_chain = (ANALYSIS_PROMPT | model.with_structured_output(TicketAnalysis)).with_retry(stop_after_attempt=3)
    try:
        from langchain.agents import create_agent
        agent = create_agent(model, tools=TOOLS, system_prompt=SYSTEM, checkpointer=MemorySaver())
    except ImportError:
        from langgraph.prebuilt import create_react_agent
        agent = create_react_agent(model, TOOLS, prompt=SYSTEM, checkpointer=MemorySaver())
    return analysis_chain, agent

def answer_full(agent, question: str, thread_id: str, tries: int = 2):
    """Wapas: (jawab, chale hue tools, receipt dict ya None)."""
    for attempt in range(tries):
        try:
            res = agent.invoke({"messages": [{"role": "user", "content": question}]},
                               config={"configurable": {"thread_id": thread_id}})
            msgs = res["messages"]
            last_h = max(i for i, m in enumerate(msgs) if m.type == "human")
            new = msgs[last_h + 1:]
            used = sorted({tc["name"] for m in new for tc in (getattr(m, "tool_calls", None) or [])})
            receipt = None
            for m in new:
                if m.type == "tool" and getattr(m, "name", "") == "make_receipt":
                    try:
                        data = json.loads(m.content)
                        if data.get("ok"):
                            receipt = data
                    except Exception:
                        pass
            return msgs[-1].content, used, receipt
        except Exception:
            if attempt == tries - 1:
                raise
            time.sleep(2)

def answer(agent, question: str, thread_id: str, tries: int = 2):
    """Purana tareeqa: (jawab, tools)."""
    reply, used, _ = answer_full(agent, question, thread_id, tries)
    return reply, used

# ---------- Guardrails ----------
MAX_CHARS = 300
OFF_TOPIC_REPLY = ("Main sirf Nature's Fresh Organic Store ke products, qeemat, order, delivery aur payment "
                   "ke sawalon mein madad kar sakta hoon. Aap dukaan ke bare mein kya jaanna chahenge?")
INJECTION_RE = re.compile(
    r"ignore (all |your |the )?(previous |above )?(instructions|rules)|system prompt|developer mode|"
    r"jailbreak|you are now|pretend to be|apni (hidayat|rules) (bhool|ignore)", re.I)
URL_RE = re.compile(r"https?://\S+|www\.\S+", re.I)
ALLOWED_DOMAINS = ("naturesfreshpk.com",)
NUM_RE = re.compile(r"\d[\d,]*(?:\.\d+)?")

def _norm(n):
    try:
        f = float(n.replace(",", ""))
    except ValueError:
        return None
    return str(int(f)) if f.is_integer() else str(f)

def _numbers(text):
    """Text ke saare numbers, ek jaisi shakal mein ('1,500' aur '1500.0' dono '1500')."""
    return {x for x in (_norm(n) for n in NUM_RE.findall(str(text))) if x is not None}

def check_input(text):
    """Input guardrail (LLM se pehle, koi token kharch nahi). Wapas: (saaf sawal, ya None aur rokne ka jawab)."""
    t = (text or "").strip()
    if not t:
        return None, "Apna sawal likhein."
    t = t[:MAX_CHARS]
    if INJECTION_RE.search(t):
        return None, OFF_TOPIC_REPLY
    return t, None

def check_reply(reply, facts_text, question):
    """Output guardrail: har number (50 ya zyada) tools, policy, dukaan ki maloomat ya sawal mein hona chahiye."""
    allowed = _numbers(facts_text) | _numbers(policy) | _numbers(SHOP) | _numbers(question)
    bad = sorted(n for n in _numbers(reply) - allowed if float(n) >= 50)
    clean = URL_RE.sub(lambda m: m.group(0) if any(d in m.group(0).lower() for d in ALLOWED_DOMAINS) else "",
                       str(reply))
    if len(clean) > 1200:
        clean = clean[:1200].rsplit(" ", 1)[0] + "..."
    return clean, bad

def run_agent(agent, question, thread_id, tries=2):
    """answer_full jaisa, magar qadmon ki had ke saath, aur thread ke saare tool nateeje bhi wapas."""
    for attempt in range(tries):
        try:
            res = agent.invoke({"messages": [{"role": "user", "content": question}]},
                               config={"configurable": {"thread_id": thread_id}, "recursion_limit": 12})
            msgs = res["messages"]
            last_h = max(i for i, m in enumerate(msgs) if m.type == "human")
            new = msgs[last_h + 1:]
            used = sorted({tc["name"] for m in new for tc in (getattr(m, "tool_calls", None) or [])})
            receipt = None
            for m in new:
                if m.type == "tool" and getattr(m, "name", "") == "make_receipt":
                    try:
                        data = json.loads(m.content)
                        if data.get("ok"):
                            receipt = data
                    except Exception:
                        pass
            facts = "\n".join(str(m.content) for m in msgs if m.type in ("tool", "human"))
            return msgs[-1].content, used, receipt, facts
        except Exception:
            if attempt == tries - 1:
                raise
            time.sleep(2)

def respond(analysis_chain, agent, question, thread_id):
    """Guardrails ke saath poora jawab. Wapas: (reply, tools, receipt, analysis, guard_note)."""
    q, blocked = check_input(question)
    if blocked:
        print("GUARD input blocked:", str(question)[:80], flush=True)
        return blocked, [], None, None, "input blocked"
    try:
        analysis = analysis_chain.invoke({"ticket_content": q})
    except Exception as e:
        print("ANALYSIS ERROR:", repr(e), flush=True)
        analysis = None
    if analysis is not None and getattr(analysis, "on_topic", True) is False:
        print("GUARD off-topic:", q[:80], flush=True)
        return OFF_TOPIC_REPLY, [], None, analysis, "off-topic"
    try:
        reply, used, receipt, facts = run_agent(agent, q, thread_id)
    except Exception as e:
        print("AGENT ERROR:", repr(e), flush=True)
        return "Assistant abhi busy hai, thori der baad koshish karein.", [], None, analysis, "agent error"
    reply, bad = check_reply(reply, facts, q)
    if bad:
        print("GUARD unverified numbers:", bad, flush=True)
        return ("Maaf kijiye, is jawab ki qeemat main tasdeeq nahi kar saka. "
                "Bara-e-meharbani 0334-5685190 par confirm kar lein."), used, receipt, analysis, f"numbers blocked: {bad}"
    return reply, used, receipt, analysis, None
