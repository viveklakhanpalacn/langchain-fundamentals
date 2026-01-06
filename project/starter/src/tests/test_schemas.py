import pytest
from src.schemas import AnswerResponse, UserIntent, SessionState
from datetime import datetime

def test_answerresponse_confidence_bounds():
    # Valid bounds
    AnswerResponse(
        question="Q?",
        answer="A",
        sources=["INV-001"],
        confidence=0.0,
        timestamp=datetime.now()
    )
    AnswerResponse(
        question="Q?",
        answer="A",
        sources=["INV-001"],
        confidence=1.0,
        timestamp=datetime.now()
    )
    # Invalid
    with pytest.raises(Exception):
        AnswerResponse(
            question="Q?",
            answer="A",
            sources=["INV-001"],
            confidence=1.1,
            timestamp=datetime.now()
        )

def test_userintent_literal_and_confidence():
    # Valid intent types
    for t in ["qa", "summarization", "calculation", "unknown"]:
        UserIntent(intent_type=t, confidence=0.5, reasoning="ok")
    # Invalid intent type
    with pytest.raises(Exception):
        UserIntent(intent_type="foo", confidence=0.5, reasoning="bad")
    # Invalid confidence
    with pytest.raises(Exception):
        UserIntent(intent_type="qa", confidence=-0.1, reasoning="bad")

def test_sessionstate_conversation_history_is_dicts():
    s = SessionState(session_id="s1", user_id="u1")
    assert isinstance(s.conversation_history, list)
    # Should store dicts only
    s.conversation_history.extend([
        {"role": "human", "content": "Hello"},
        {"role": "ai", "content": "Hi there"}
    ])
    for m in s.conversation_history:
        assert isinstance(m, dict)
        assert "role" in m and "content" in m
