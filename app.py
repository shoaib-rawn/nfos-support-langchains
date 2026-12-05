import os, uuid
import streamlit as st

st.set_page_config(page_title="NFOS customer support", page_icon="🛒", layout="centered",
                   initial_sidebar_state="expanded")
for key in ["GROQ_API_KEY", "CHAT_MODEL"]:
    try:
        os.environ.setdefault(key, st.secrets[key])
    except Exception:
        pass
if not os.environ.get("GROQ_API_KEY"):
    st.error("GROQ_API_KEY missing. Add it in the app's Streamlit secrets.")
    st.stop()

import nfos_core

CHAT_MODEL = os.environ.get("CHAT_MODEL", "openai/gpt-oss-20b")

@st.cache_resource
def load(model_name):
    return nfos_core.build(model_name)

@st.cache_data
def catalog():
    df = nfos_core.rates.copy()
    df["name"] = df["name"].astype(str)
    df["aliases"] = df["aliases"].fillna("").astype(str)
    df["stock"] = df["in_stock"].map(lambda v: "Yes" if bool(v) else "Out of stock")
    return df

analysis_chain, agent = load(CHAT_MODEL)

MAX_MSG, MAX_CHARS = 20, 300
ss = st.session_state
ss.setdefault("thread_id", str(uuid.uuid4()))
ss.setdefault("history", [])          # (role, text, receipt ya None)
ss.setdefault("last", None)

st.title("NFOS customer support")
st.caption(f"LangChain + LangGraph agent · prices from the real rate list · English or Roman Urdu · model: {CHAT_MODEL}")

with st.sidebar:
    tab_items, tab_info = st.tabs(["Shop items", "Analysis"])

    with tab_items:
        cat = catalog()
        q_item = st.text_input("Search item", placeholder="castor, honey, arandi")
        pick = st.selectbox("Category", ["All"] + sorted(cat["category"].dropna().astype(str).unique().tolist()))
        only_stock = st.checkbox("Only in stock")

        view = cat
        if q_item.strip():
            s = q_item.strip().lower()
            view = view[view["name"].str.lower().str.contains(s, regex=False) |
                        view["aliases"].str.lower().str.contains(s, regex=False)]
        if pick != "All":
            view = view[view["category"].astype(str) == pick]
        if only_stock:
            view = view[view["stock"] == "Yes"]

        st.caption(f"{len(view)} of {len(cat)} items · prices for Dec 2026")
        st.dataframe(view[["name", "size", "price_pkr", "stock"]], hide_index=True, height=360,
                     column_config={"name": "Item", "size": "Size",
                                    "price_pkr": st.column_config.NumberColumn("Price", format="Rs %d"),
                                    "stock": "Stock"})
        st.caption("Chat mein naam aur size aise likho: 'Castor Oil 500 ML x2'")

    with tab_info:
        if ss.last:
            a, used = ss.last
            st.metric("Category", a.category)
            st.write(f"Sentiment: **{a.sentiment}**")
            st.write(f"Urgency: **{a.urgency_score}/5**")
            st.write(f"Language: **{a.language}**")
            st.write(f"Tools used: {', '.join(used) or 'none'}")
            st.caption(a.summary)
        else:
            st.caption("Send a message to see the analysis.")

    st.divider()
    if st.button("New conversation"):
        ss.thread_id, ss.history, ss.last = str(uuid.uuid4()), [], None
        st.rerun()
    st.caption(f"Messages: {len(ss.history) // 2}/{MAX_MSG}")

def show_receipt(rec, key):
    text = nfos_core.receipt_text(rec)
    st.code(text, language=None)
    st.download_button("Download receipt", data=text, file_name=f"{rec['receipt_id']}.txt",
                       mime="text/plain", key=key)

for i, (role, text, rec) in enumerate(ss.history):
    with st.chat_message(role):
        st.markdown(text)
        if rec:
            show_receipt(rec, f"dl_{i}")

if not ss.history:
    st.info("Left side par dukaan ke saare items hain. Try: 'Castor oil 500 ml kitne ka hai?' · "
            "'Mera order NF1002 hai, kab aayega?' · '2 castor oil 500 ml Lahore mangwana hai, bill bana do'")

q = st.chat_input("Apna sawal likho...")
if q:
    q = q.strip()[:MAX_CHARS]
    if len(ss.history) // 2 >= MAX_MSG:
        st.warning("Is session ki had poori ho gayi. 'New conversation' dabao.")
    else:
        ss.history.append(("user", q, None))
        with st.chat_message("user"):
            st.markdown(q)
        with st.chat_message("assistant"):
            with st.spinner("Soch raha hoon..."):
                try:
                    reply, used, rec = nfos_core.answer_full(agent, q, ss.thread_id)
                except Exception as e:
                    print("AGENT ERROR:", repr(e), flush=True)
                    reply = ("Assistant abhi busy hai, thori der baad koshish karein. "
                             f"(debug: {type(e).__name__}: {str(e)[:200]})")
                    used, rec = [], None
                try:
                    analysis = analysis_chain.invoke({"ticket_content": q})
                except Exception as e:
                    print("ANALYSIS ERROR:", repr(e), flush=True)
                    analysis = None
            st.markdown(reply)
        ss.history.append(("assistant", reply, rec))
        if analysis:
            ss.last = (analysis, used)
        st.rerun()
