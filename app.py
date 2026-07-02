"""
app.py

Streamlit dashboard for the AI Business Analyst Copilot.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from dotenv import load_dotenv

load_dotenv(dotenv_path=Path(__file__).resolve().parent / ".env", override=True)

import streamlit as st

from ai_engine import (
    AIEngineError,
    analyze_requirement,
)

st.set_page_config(
    page_title="AI Business Analyst Copilot",
    page_icon="📊",
    layout="wide",
)

st.title("AI Business Analyst Copilot")
st.subheader("Analyze software requirements and generate structured project insights.")

requirement = st.text_area(
    "Client Requirement",
    height=300,
    placeholder="Paste the client requirement here...",
)

if st.button("Analyze", type="primary", use_container_width=True):

    if not requirement.strip():
        st.warning("Please enter the client requirement.")
        st.stop()

    with st.spinner("Analyzing requirements..."):

        try:
            result = analyze_requirement(requirement)

        except AIEngineError as exc:
            st.error(str(exc))
            st.stop()

        except Exception as exc:
            st.exception(exc)
            st.stop()

    score = int(result.get("requirement_completeness_score", 0))
    readiness = result.get("project_readiness", "UNKNOWN")

    if readiness.upper() == "READY":
        badge = "🟢 READY"
    elif readiness.upper() == "NEEDS CLARIFICATION":
        badge = "🟡 NEEDS CLARIFICATION"
    else:
        badge = "🔴 NOT READY"

    st.divider()

    st.subheader("Project Summary")

    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric("Requirement Score", f"{score}%")

    with col2:
        st.metric("Project Readiness", readiness)

    with col3:
        st.metric("Status", badge)

    st.progress(score / 100)

    st.divider()

    card1, card2 = st.columns(2)

    with card1:
        st.info(result.get("score_reason", "Not available."))

    with card2:
        st.info(result.get("readiness_reason", "Not available."))

    section_titles = [
        ("Facts", "facts"),
        ("Functional Requirements", "functional_requirements"),
        ("Non Functional Requirements", "non_functional_requirements"),
        ("Missing Requirements", "missing_requirements"),
        ("Ambiguous Statements", "ambiguous_statements"),
        ("Clarification Questions", "clarification_questions"),
        ("Risks", "risks"),
        ("Development Phases", "development_phases"),
        ("Test Cases", "test_cases"),
        ("Scope Creep", "scope_creep"),
        ("Developer Version", "developer_version"),
        ("Manager Version", "manager_version"),
        ("Client Version", "client_version"),
        ("Executive Summary", "executive_summary"),
        ("Recommendations", "recommendations"),
    ]

    for title, key in section_titles:
        with st.expander(title, expanded=False):
            value: Any = result.get(key)

            if value is None:
                st.write("Not available.")

            elif isinstance(value, list):
                if not value:
                    st.write("None")

                else:
                    for item in value:
                        if isinstance(item, dict):
                            st.json(item)
                        else:
                            st.write(f"- {item}")

            elif isinstance(value, dict):
                st.json(value)

            else:
                st.write(value)