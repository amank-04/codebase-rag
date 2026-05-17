import json
import os

import streamlit as st

from src.generation.llm import stream_rag_response
from src.ingestion.indexer import retrieve_hybrid
from src.ingestion.loader import get_username_repo
from src.main import add_new_repo  # Import your ETL function
from src.utils.postprocess import consolidate_results

# --- Persistent Repo Tracking ---
REPO_DB_FILE = "indexed_repos.json"


def load_repos() -> list[dict]:
    """Loads previously indexed repos from a local JSON file."""
    if os.path.exists(REPO_DB_FILE):
        with open(REPO_DB_FILE, "r") as f:
            return json.load(f)
    return []


def save_repo(repo_name: str, repo_url: str) -> list[dict]:
    """Saves a newly indexed repo to the local JSON file."""
    repos = load_repos()
    # Check if it already exists to prevent duplicates
    if not any(r["name"] == repo_name for r in repos):
        repos.append({"name": repo_name, "url": repo_url})
        with open(REPO_DB_FILE, "w") as f:
            json.dump(repos, f)
    return repos


# --- Page Config ---
st.set_page_config(page_title="Codebase RAG", page_icon="🧠", layout="wide")
st.title("🧠 Local Codebase RAG")

# Load persistent repos into state on boot
if "available_repos" not in st.session_state:
    st.session_state.available_repos = load_repos()

# --- Sidebar ---
with st.sidebar:
    st.header("📚 Repositories")

    # 1. Select Existing Repo
    if st.session_state.available_repos:
        repo_names = [r["name"] for r in st.session_state.available_repos]
        active_repo_name = st.selectbox("Select a codebase to query:", repo_names)
        st.session_state.active_repo = active_repo_name
    else:
        st.info("No repositories indexed yet.")
        st.session_state.active_repo = None

    st.divider()

    # 2. Add New Repo
    st.subheader("➕ Add New Repository")
    new_repo_url = st.text_input("Git URL (e.g., https://github.com/user/repo.git)")

    if st.button("Index Repository", type="primary", use_container_width=True):
        if new_repo_url:
            repo_name = get_username_repo(new_repo_url)

            with st.spinner(
                f"Cloning & Indexing `{repo_name}`...\nThis might take a few minutes depending on the repo size."
            ):
                try:
                    # Trigger the ETL Pipeline
                    add_new_repo(new_repo_url)

                    # Save state persistently
                    st.session_state.available_repos = save_repo(
                        repo_name, new_repo_url
                    )
                    st.session_state.active_repo = repo_name

                    st.success(f"✅ Successfully indexed {repo_name}!")
                    st.rerun()  # Instantly refresh the UI to update the selectbox
                except Exception as e:
                    st.error(f"❌ Failed to index: {e}")
        else:
            st.warning("Please enter a valid Git URL.")

# --- Gatekeeper: Require a selected repo ---
if not st.session_state.active_repo:
    st.warning(
        "👈 Please add and select a repository from the sidebar to begin chatting."
    )
    st.stop()  # Halts the rest of the UI from rendering

# --- Main Chat Interface ---
if "messages" not in st.session_state:
    st.session_state.messages = []

# Display past chat messages
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# Chat Input
if prompt := st.chat_input(f"Ask a question about {st.session_state.active_repo}..."):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    # Generate Response
    with st.chat_message("assistant"):
        with st.spinner("Retrieving context from Qdrant..."):
            raw_results = retrieve_hybrid(
                query=prompt,
                repo_name=st.session_state.active_repo,  # Inject the selected repo
                limit=25,
            )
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

            message_placeholder.markdown(full_response)
        else:
            full_response = "I cannot find the answer in the provided codebase context."
            message_placeholder.markdown(full_response)

    st.session_state.messages.append({"role": "assistant", "content": full_response})
