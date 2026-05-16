import streamlit as st

from src.generation.llm import stream_rag_response
from src.ingestion.indexer import retrieve_hybrid
from src.ingestion.loader import get_username_repo
from src.utils.postprocess import consolidate_results

# Page Config
st.set_page_config(page_title="Codebase RAG", page_icon="🧠", layout="wide")
st.title("🧠 Local Codebase RAG")

# --- Sidebar settings ---
with st.sidebar:
    st.header("Settings")
    repo_url = st.text_input(
        "Repository URL",
        value="https://github.com/gothinkster/react-redux-realworld-example-app.git",
    )
    repo_name = get_username_repo(repo_url)
    st.caption(f"Active Repo: `{repo_name}`")

# --- Chat History State ---
if "messages" not in st.session_state:
    st.session_state.messages = []

# Display past chat messages
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# --- Main Chat Input ---
if prompt := st.chat_input("Ask a question about the codebase..."):
    # Add user query to history
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    # Generate response
    with st.chat_message("assistant"):
        with st.spinner("Retrieving context from Qdrant..."):
            raw_results = retrieve_hybrid(query=prompt, repo_name=repo_name, limit=25)
            consolidated = consolidate_results(raw_results, score_threshold=0.30)

        # Display the retrieved files in an expandable UI component
        if consolidated:
            with st.expander(f"📁 Context retrieved from {len(consolidated)} files"):
                for doc in consolidated:
                    st.code(
                        f"// {doc['file_path']}\n// Components: {doc['components_found']}",
                        language="javascript",
                    )
        else:
            st.warning("No relevant code found in the database.")

        # Stream the LLM response
        st.markdown("### Answer")
        message_placeholder = st.empty()
        full_response = ""

        if consolidated:
            stream = stream_rag_response(query=prompt, retrieved_payloads=consolidated)
            for chunk in stream:
                full_response += chunk["message"]["content"]
                message_placeholder.markdown(full_response + "▌")

            # Final render without the cursor
            message_placeholder.markdown(full_response)
        else:
            full_response = (
                "I couldn't find any relevant context in the database to answer that."
            )
            message_placeholder.markdown(full_response)

    # Save to history
    st.session_state.messages.append({"role": "assistant", "content": full_response})
