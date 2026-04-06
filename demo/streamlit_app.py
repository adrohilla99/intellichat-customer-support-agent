"""IntelliChat Streamlit demo interface.

Connects to the running FastAPI backend at http://localhost:8000.
Run the backend first with: make serve
Then launch this with: streamlit run demo/streamlit_app.py
"""

import uuid

import requests
import streamlit as st

API_BASE = "http://localhost:8000"

st.set_page_config(page_title="IntelliChat", page_icon="💬", layout="centered")
st.title("IntelliChat — Customer Support Demo")

# Initialize session state
if "session_id" not in st.session_state:
    st.session_state.session_id = str(uuid.uuid4())[:8]
if "messages" not in st.session_state:
    st.session_state.messages = []
if "last_conversation_id" not in st.session_state:
    st.session_state.last_conversation_id = None

# Sidebar: session info and API status
with st.sidebar:
    st.subheader("Session")
    st.code(st.session_state.session_id)

    if st.button("New Session"):
        st.session_state.session_id = str(uuid.uuid4())[:8]
        st.session_state.messages = []
        st.session_state.last_conversation_id = None
        st.rerun()

    st.divider()
    st.caption("Backend must be running at localhost:8000")
    try:
        health = requests.get(f"{API_BASE}/health", timeout=2)
        if health.status_code == 200:
            st.success("API: online")
        else:
            st.error("API: error")
    except requests.exceptions.ConnectionError:
        st.error("API: offline — run `make serve`")

    st.divider()
    st.caption("**Example messages to try:**")
    st.markdown(
        "- Where is my order?\n"
        "- I want a refund\n"
        "- My item arrived damaged\n"
        "- I can't log into my account\n"
        "- I want to speak to a manager"
    )

# Display chat history
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.write(msg["content"])
        if msg["role"] == "assistant" and "meta" in msg:
            meta = msg["meta"]
            st.caption(
                f"Intent: `{meta['intent']}` | "
                f"Confidence: `{meta['confidence']:.2f}` | "
                f"Routing: `{meta['routing']}`"
            )

# Feedback widget shown after the last bot response
if st.session_state.last_conversation_id is not None:
    with st.expander("Rate this response"):
        conv_id = st.session_state.last_conversation_id
        rating = st.slider("Rating (1 = poor, 5 = excellent)", 1, 5, 4, key=f"rating_{conv_id}")
        corrected_intent = st.text_input(
            "Correct intent if wrong (e.g. order_status)", key=f"ci_{conv_id}"
        )
        comment = st.text_input("Comment (optional)", key=f"comment_{conv_id}")

        if st.button("Submit Feedback", key=f"submit_{conv_id}"):
            payload = {
                "conversation_id": conv_id,
                "rating": rating,
                "corrected_intent": corrected_intent or None,
                "comment": comment or None,
            }
            try:
                fb_resp = requests.post(f"{API_BASE}/feedback", json=payload, timeout=5)
                if fb_resp.status_code == 200:
                    st.success("Feedback recorded. Thank you!")
                    st.session_state.last_conversation_id = None
                else:
                    st.error(f"Feedback error: {fb_resp.text}")
            except requests.exceptions.ConnectionError:
                st.error("Could not reach the API.")

# Chat input
if user_input := st.chat_input("Type your support question..."):
    st.session_state.messages.append({"role": "user", "content": user_input})

    with st.chat_message("user"):
        st.write(user_input)

    with st.spinner(""):
        try:
            resp = requests.post(
                f"{API_BASE}/chat",
                json={"session_id": st.session_state.session_id, "message": user_input},
                timeout=10,
            )
            if resp.status_code == 200:
                data = resp.json()
                bot_text = data["response"]
                meta = {
                    "intent": data["intent"],
                    "confidence": data["confidence"],
                    "routing": data["routing"],
                }
                st.session_state.last_conversation_id = data["conversation_id"]
                st.session_state.messages.append(
                    {"role": "assistant", "content": bot_text, "meta": meta}
                )
                with st.chat_message("assistant"):
                    st.write(bot_text)
                    st.caption(
                        f"Intent: `{meta['intent']}` | "
                        f"Confidence: `{meta['confidence']:.2f}` | "
                        f"Routing: `{meta['routing']}`"
                    )
            else:
                st.error(f"API error {resp.status_code}: {resp.text}")
        except requests.exceptions.ConnectionError:
            st.error("Cannot reach the API. Is the backend running? Run: `make serve`")
