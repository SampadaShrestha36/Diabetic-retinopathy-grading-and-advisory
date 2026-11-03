"""
Advisor service used by the Django chat endpoint.

RAG is off by default (settings.RAG_ENABLED). The RAG stack (rag_chain and its
langchain / chromadb dependencies) is imported only inside the enabled branch,
never at module level, so a server with RAG off never loads it.
"""

import threading

from django.conf import settings

NOT_ENABLED_MESSAGE = "The advisor is not enabled on this server."
MISSING_KEY_MESSAGE = (
    "The advisor is not configured: the API_KEY setting is missing on the server."
)
FAILED_MESSAGE = "The advisor could not answer right now. Please try again later."

_chain = None
_chain_lock = threading.Lock()


def _get_chain():
    """Build the conversational chain once (lazy singleton, like app.py)."""
    global _chain
    if _chain is None:
        with _chain_lock:
            if _chain is None:
                from rag_chain import build_conversational_chain  # lazy import

                _chain = build_conversational_chain()
    return _chain


def get_advisor_answer(message, context, session_key):
    if not settings.RAG_ENABLED:
        return NOT_ENABLED_MESSAGE

    try:
        chain = _get_chain()
        response = chain.invoke(
            {
                "input": message,
                "grade": context["grade"],
                "grade_name": context["grade_name"],
                "confidence": context["confidence"],
                "uncertainty_status": context["uncertainty_status"],
            },
            config={"configurable": {"session_id": session_key}},
        )
        return response["answer"]
    except Exception as exc:
        # build_llm raises a bare EnvironmentError (== OSError) when API_KEY is unset;
        # subclasses such as ConnectionError are real call failures.
        if type(exc) is EnvironmentError:
            return MISSING_KEY_MESSAGE
        # Only the exception type is returned: provider errors can echo request details.
        return f"{FAILED_MESSAGE} ({type(exc).__name__})"
