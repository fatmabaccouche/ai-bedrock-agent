import re
import streamlit as st
import app.tools.python_tool as pt

SUGGESTED = [
    "Characteristics of LM741 op-amp",
    "Limites CEM selon CISPR 22",
    "FFT of a 50Hz signal at 1000Hz",
    "What is 4G LTE ?",
    "ما هي مميزات مكثف MKP ؟",
]


def render_history():
    for i, msg in enumerate(st.session_state.messages):
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if i in st.session_state.get("graphs", {}):
                img_b64 = st.session_state["graphs"][i]
                st.markdown(
                    f'<img src="data:image/png;base64,{img_b64}" '
                    f'style="width:100%; border-radius:12px; margin-top:8px;"/>',
                    unsafe_allow_html=True,
                )


def detect_language(text: str) -> str:
    if sum(1 for c in text if '\u0600' <= c <= '\u06FF') > 2:
        return "arabic"
    english = ["what","how","why","when","where","who","is","are","the",
               "a","an","tell","give","show","explain","describe","can",
               "could","trace","characteristics","limits"]
    if any(w in text.lower().split() for w in english):
        return "english"
    return "french"


def inject_language_instruction(question: str) -> str:
    lang = detect_language(question)
    if lang == "arabic":
        return "أجب على هذا السؤال باللغة العربية فقط:\n" + question
    elif lang == "english":
        return "Answer this question in English only:\n" + question
    return "Réponds à cette question en français uniquement:\n" + question


def render_chat(agent, config: dict):

    if not st.session_state.get("messages"):
        pills = "".join([
            f'<span class="suggestion-pill">{q}</span>'
            for q in SUGGESTED
        ])
        st.markdown(
            f'<div class="suggestions-wrap">{pills}</div>',
            unsafe_allow_html=True,
        )

    question = st.chat_input("Ask anything...")

    if not question:
        return

    st.session_state.turn_count += 1

    if st.session_state.turn_count > 8:
        import time
        st.session_state.thread_id = f"thread-{time.time()}"
        st.session_state.turn_count = 1
        config["configurable"]["thread_id"] = st.session_state.thread_id

    st.session_state.messages.append({"role": "user", "content": question})

    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        steps = st.expander("Reasoning", expanded=False)
        placeholder = st.empty()
        graph_slot = st.empty()
        response = ""
        pt.last_graph_b64 = None

        enriched = inject_language_instruction(question)

        for event, metadata in agent.stream(
            {"messages": [{"role": "user", "content": enriched}]},
            config=config,
            stream_mode="messages",
        ):
            if hasattr(event, "tool_calls") and event.tool_calls:
                for call in event.tool_calls:
                    steps.markdown(f"`{call['name']}` ← `{call['args']}`")

            if type(event).__name__ == "ToolMessage":
                steps.markdown(f"`{getattr(event,'name','tool')}` → {event.content}")
                continue

            if hasattr(event, "content"):
                content = event.content
                if isinstance(content, str) and content:
                    response += content
                elif isinstance(content, list):
                    for block in content:
                        if isinstance(block, dict) and block.get("text"):
                            response += block["text"]

                clean = re.sub(
                    r"<thinking>.*?</thinking>", "", response, flags=re.DOTALL
                ).strip()
                if clean:
                    placeholder.markdown(clean + "▌")

        if response:
            clean = re.sub(
                r"<thinking>.*?</thinking>", "", response, flags=re.DOTALL
            ).strip()
            placeholder.markdown(clean)
            response = clean

        if pt.last_graph_b64:
            graph_slot.markdown(
                f'<img src="data:image/png;base64,{pt.last_graph_b64}" '
                f'style="width:100%; border-radius:12px; margin-top:12px;"/>',
                unsafe_allow_html=True,
            )
            st.session_state.graphs[len(st.session_state.messages)] = pt.last_graph_b64

    st.session_state.messages.append({"role": "assistant", "content": response})

    if len(st.session_state.messages) > 20:
        st.session_state.messages = st.session_state.messages[-20:]