import os, uuid
import streamlit as st

st.set_page_config(page_title="NFOS customer support", page_icon="🛒", layout="centered")
try:
    os.environ.setdefault("GROQ_API_KEY", st.secrets["GROQ_API_KEY"])
except Exception:
    pass
if not os.environ.get("GROQ_API_KEY"):
    st.error("GROQ_API_KEY missing. Add it in the app's Streamlit secrets.")
    st.stop()

import nfos_core

@st.cache_resource
def load():
    return nfos_core.build()          # model aur agent ek dafa banenge, sab sessions ke liye

analysis_chain, agent = load()

MAX_MSG, MAX_CHARS = 20, 300
ss = st.session_state
ss.setdefault("thread_id", str(uuid.uuid4()))     # har browser session ka apna thread
ss.setdefault("history", [])
ss.setdefault("last", None)

st.title("NFOS customer support")
st.caption("LangChain + LangGraph agent · prices from the real rate list · English or Roman Urdu")

with st.sidebar:
    st.subheader("Last message analysis")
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
    if st.button("New conversation"):
        ss.thread_id, ss.history, ss.last = str(uuid.uuid4()), [], None
        st.rerun()
    st.caption(f"Messages: {len(ss.history) // 2}/{MAX_MSG}")

for role, text in ss.history:
    with st.chat_message(role):
        st.markdown(text)

if not ss.history:
    st.info("Try: 'Castor oil 500 ml kitne ka hai?' · 'Mera order NF1002 hai, kab aayega?' · "
            "'Lahore ke liye delivery charges?'")

q = st.chat_input("Apna sawal likho...")
if q:
    q = q.strip()[:MAX_CHARS]
    if len(ss.history) // 2 >= MAX_MSG:
        st.warning("Is session ki had poori ho gayi. 'New conversation' dabao.")
    else:
        ss.history.append(("user", q))
        with st.chat_message("user"):
            st.markdown(q)
        with st.chat_message("assistant"):
            with st.spinner("Soch raha hoon..."):
                try:
                    reply, used = nfos_core.answer(agent, q, ss.thread_id)
                except Exception:
                    reply, used = "Assistant abhi busy hai, thori der baad koshish karein.", []
                try:
                    analysis = analysis_chain.invoke({"ticket_content": q})
                except Exception:
                    analysis = None
            st.markdown(reply)
        ss.history.append(("assistant", reply))
        if analysis:
            ss.last = (analysis, used)
        st.rerun()
