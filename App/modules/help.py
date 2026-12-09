import json
import os
from pathlib import Path

import streamlit as st
from requests import ConnectionError, HTTPError, RequestException, Timeout

from assistant_prompt import REPLY_TOKEN_BUDGET, system_prompt
from bioautoml.web_limits import SAMPLE_LIMIT_TEXT
from utils.blablador import ChatCompletions, Models

BLABLADOR_LINK = "[Blablador](https://blablador.fz-juelich.de/)"
CONNECTION_ERROR = "We couldn't connect to Blablador."


def _reply_error(error):
    if isinstance(error, HTTPError) and error.response is not None:
        status = error.response.status_code
        if status in (401, 403) or 500 <= status < 600:
            return CONNECTION_ERROR
    if isinstance(error, (ConnectionError, Timeout)):
        return CONNECTION_ERROR
    return "Blablador couldn't return a reply. Please send your question again."


def _toggle_chat():
    st.session_state.chat_open = not st.session_state.get("chat_open", False)


def _get_reply(api_key, page, history, question):
    model_ids = Models(api_key=api_key).get_model_ids()
    completion = ChatCompletions(api_key=api_key, model=model_ids[0], max_tokens=REPLY_TOKEN_BUDGET)
    messages = [
        {"role": "system", "content": system_prompt(page)},
        *history,
        question,
    ]
    reply = json.loads(completion.get_completion(messages))["choices"][0]["message"]["content"]
    if not isinstance(reply, str) or not reply.strip():
        raise ValueError("Empty assistant reply")
    return reply


@st.fragment
def assistant_chat(page):
    is_open = st.session_state.get("chat_open", False)
    with st.container(key="chat_dock"):
        with st.container(key="chat_header", horizontal=True, vertical_alignment="center"):
            st.button(
                "Minimize" if is_open else "Ask our AI assistant",
                icon=":material/expand_more:" if is_open else ":material/chat:",
                key="chat_toggle",
                on_click=_toggle_chat,
                type="secondary" if is_open else "primary",
            )
            if is_open:
                st.markdown("**AI assistant**")
        if not is_open:
            return

        st.caption("I can guide you through BioAutoML-FAST, but I can make mistakes. Double-check important details.")
        st.html(Path(__file__).with_name("chat_viewport.html"), unsafe_allow_javascript=True)
        history = st.session_state.setdefault("chat_history", [])
        transcript = st.container(key="chat_transcript", height=300, border=False)
        api_key = os.environ.get("BLABLADOR_API_KEY", "").strip()
        status = st.empty()
        connected = api_key and st.session_state.get("chat_connected", False)
        status.caption(f"Connected to {BLABLADOR_LINK}" if connected else f"AI service: {BLABLADOR_LINK}")
        prompt = st.chat_input("Ask about BioAutoML-FAST", key="chat_input", disabled=not api_key)
        with transcript:
            if history or (prompt and prompt.strip()):
                st.button("Clear conversation", key="chat_clear", type="tertiary", on_click=history.clear)
            for message in history:
                avatar = "imgs/icon.png" if message["role"] == "assistant" else None
                with st.chat_message(message["role"], avatar=avatar):
                    st.markdown(message["content"])

            if not api_key:
                st.session_state.chat_connected = False
                st.error(CONNECTION_ERROR)
                return
            if not prompt or not prompt.strip():
                if not history:
                    st.caption(f"You're on **{page}**. What would you like help with?")
                return

            question = {"role": "user", "content": prompt.strip()}
            with st.chat_message("user"):
                st.markdown(question["content"])
            try:
                with st.spinner("Thinking..."):
                    reply = _get_reply(api_key, page, history, question)
            except (RequestException, ValueError, IndexError, KeyError, TypeError) as error:
                st.session_state.chat_connected = False
                status.caption(f"AI service: {BLABLADOR_LINK}")
                st.error(_reply_error(error))
                return
            st.session_state.chat_connected = True
            status.caption(f"Connected to {BLABLADOR_LINK}")
            history.extend([question, {"role": "assistant", "content": reply}])
            with st.chat_message("assistant", avatar="imgs/icon.png"):
                st.markdown(reply)


def faq():
    st.markdown("### Frequently Asked Questions")

    st.markdown("Here you can find the common questions users may have using the platform:")

    with st.expander("**What kind of data can I submit to BioAutoML-FAST?**"):
        st.markdown(f"""
        BioAutoML-FAST accepts nucleotide (DNA/RNA) or amino acid sequences in FASTA format. For sequence-based analyses, users may upload:
        - FASTA files for classification (multiple labeled files, one per class), or
        - FASTA files for regression (sequences associated with quantitative values, specified at the end of each header after the | character).

        {SAMPLE_LIMIT_TEXT}

        Both training and test/prediction datasets are supported. When no test set is provided, BioAutoML-FAST automatically evaluates models using 10-fold cross-validation.
        All feature extraction and preprocessing steps are handled automatically by the platform.

        No prior knowledge of machine learning or feature engineering is required.
        """)

    with st.expander("**Do I need to choose features, models, or parameters?**"):
        st.markdown("""
        No. BioAutoML-FAST is designed for users without machine-learning expertise. Once sequences are uploaded, the platform automatically:
        - extracts a diverse set of biologically meaningful sequence descriptors;
        - selects and trains appropriate machine-learning models;
        - performs internal validation and performance assessment;
        - identifies the best-performing model and feature set.
        """)

    with st.expander("**How should I interpret the results and visualizations?**"):
        st.markdown("""
        BioAutoML-FAST provides multiple result tabs to support interpretation and exploration of the trained model:
        - Performance metrics summarize prediction accuracy using standard measures (e.g., MCC, AUC, RMSE).
        - Dimensionality reduction plots (PCA, t-SNE, UMAP) show how samples cluster based on extracted features.
        - Feature distribution and correlation analyses help identify informative or redundant descriptors.
        - Confusion matrices (for classification) highlight correct and incorrect predictions.

        These visualizations are intended to support biological insight and exploratory analysis, not only numerical performance comparison.
        """)

    with st.expander("**Can I use BioAutoML-FAST with unpublished or sensitive data?**"):
        st.markdown("""
        Yes. BioAutoML-FAST offers an optional encrypted submission and processing mode for sensitive or unpublished datasets.

        When encryption is enabled:

        - all job files are encrypted using a user-defined password,
        - intermediate files are removed after encryption,
        - only encrypted archives are stored on the server.

        This allows users to benefit from standardized analysis and benchmarking while protecting proprietary or confidential sequence data.
        """)

    with st.expander("**How can I reuse or share models generated by BioAutoML-FAST?**"):
        st.markdown("""
        Models generated by BioAutoML-FAST can be:

        - downloaded for local use,
        - reused for prediction on new datasets within the platform,
        - optionally submitted for inclusion in the curated model repository.

        To share a model, users provide:

        - the Job ID of a completed, non-encrypted analysis,
        - a description of the dataset and biological task,
        - a DOI for the associated publication.

        Submitted models undergo manual review to ensure quality, documentation, and relevance before being added as reusable benchmarking resources.
        """)

    with st.expander("**How long are results stored, and how long will the platform be maintained?**"):
        st.markdown("""
            User submissions and results are currently stored for **30 days** after job completion.
            This retention period may be extended in the future as storage capacity and usage patterns evolve.

            BioAutoML-FAST is planned to be actively maintained for **at least five years**, with regular updates, new features, and model repository expansions released over time.
        """)

    with st.expander("**Can I use BioAutoML-FAST for commercial purposes?**"):
        st.markdown("""
            Yes. BioAutoML-FAST is released under the **MIT License**, which permits both academic and commercial use, including modification and redistribution, provided that the original copyright notice and license are retained.
        """)

def tutorials():
    st.markdown("### Video Tutorials")

    st.markdown("Here you will find practical use-case video tutorials that guide you through the platform and demonstrate how to navigate and use its main features:")

    with st.expander("**Use case 1: Exploring results in the platform**"):
        _l, col, _r = st.columns([1, 3, 1])
        with col:
            st.video("videos/video1.mp4")

    with st.expander("**Use case 2: Training a classification model from scratch to predict labeled data**"):
        _l, col, _r = st.columns([1, 3, 1])
        with col:
            st.video("videos/video2.mp4")

    with st.expander("**Use case 3: Training a regression model from scratch to predict unlabeled data**"):
        _l, col, _r = st.columns([1, 3, 1])
        with col:
            st.video("videos/video3.mp4")

    with st.expander("**Use case 4: Reusing models trained within the platform**"):
        _l, col, _r = st.columns([1, 3, 1])
        with col:
            st.video("videos/video4.mp4")

    with st.expander("**Use case 5: Using trained models from the repository to predict unlabeled data**"):
        _l, col, _r = st.columns([1, 3, 1])
        with col:
            st.video("videos/video5.mp4")

    with st.expander("**Use case 6: Adding new models to the repository**"):
        _l, col, _r = st.columns([1, 3, 1])
        with col:
            st.video("videos/video6.mp4")

    with st.expander("**Use case 7: Getting more help**"):
        _l, col, _r = st.columns([1, 3, 1])
        with col:
            st.video("videos/video7.mp4")

def runUI():
    with st.expander("Using the platform"):
        st.info("""
            This section provides frequently asked questions and video tutorials to help you get started with BioAutoML-FAST.

            If this page does not answer your questions, please feel free to contact the corresponding authors by email:
            brenoslivio@usp.br, bonidia@utfpr.edu.br, ulisses.rocha@ufz.de.
        """)

    _l, col2, _r = st.columns([2, 3, 2])
    with col2:
        st.image("imgs/overview.webp", caption="Overview of the platform with the four main modules.")

    faq()

    tutorials()

if __name__ == "__main__":
    runUI()
