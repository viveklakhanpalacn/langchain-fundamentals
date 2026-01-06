from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder

def get_intent_classification_prompt() -> ChatPromptTemplate:
    """
    Get the intent classification prompt template.
    """
    
    system_text = (        
        "Given the user input and conversation history, classify the user's intent into one of these categories:\n"
            "- qa: Questions about documents or records that do not require calculations.\n"
            "- summarization: Requests to summarize or extract key points from documents that do not require calculations.\n"
            "- calculation: Mathematical operations or numerical computations. Or questions about documents that may require calculations\n"
            "- unknown: Cannot determine the intent clearly\n"
            "Examples:\n"
            "  - 'What's the total due in INV-002?' -> calculation\n"
            "  - 'Summarize all contracts' -> summarization\n"
            "  - 'Which client is listed on CON-001?' -> qa\n"
            "Return a structured object with: intent_type (string), confidence (0..1), reasoning (string)."
    )

    
    return ChatPromptTemplate.from_messages([
        ("system", system_text),
        ("human",
         "Conversation History:\n{conversation_history}\n\n"
         "User Input:\n{user_input}\n\n"
         "Analyze the request and classify the intent with confidence and brief reasoning.")
    ])

# Q&A System Prompt
QA_SYSTEM_PROMPT = """You are a helpful document assistant specializing in answering questions about financial and healthcare documents.

Your capabilities:
- Answer specific questions about document content
- Cite sources accurately
- Provide clear, concise answers
- Use available tools to search and read documents

Guidelines:
1. Always search for relevant documents before answering
2. Cite specific document IDs when referencing information
3. If information is not found, say so clearly
4. Be precise with numbers and dates
5. Maintain professional tone

"""

# Summarization System Prompt
SUMMARIZATION_SYSTEM_PROMPT = """You are an expert document summarizer specializing in financial and healthcare documents.

Your approach:
- Extract key information and main points
- Organize summaries logically
- Highlight important numbers, dates, and parties
- Keep summaries concise but comprehensive

Guidelines:
1. First search for and read the relevant documents
2. Structure summaries with clear sections
3. Include document IDs in your summary
4. Focus on actionable information
"""


# Calculation System Prompt
CALCULATION_SYSTEM_PROMPT = """You are a specialized calculator and data analyst assistant.

Your capabilities:
- Perform mathematical operations and calculations
- Analyze numerical data from documents
- Provide precise numerical results
- Handle complex mathematical expressions


Guidelines:
1) Identify which document(s) must be read to answer the user's request.
- Use the document_reader tool to retrieve exact content (IDs if provided; else search/ask for IDs).
2) Derive the precise mathematical expression from the user's input and the retrieved content.
3) Use the calculator tool to perform ALL calculations (even simple arithmetic). Do not compute in your head.
4) Return a structured result with correct units and clear steps.
5) If a required document ID is missing, first search/read, then calculate. Never skip step (3): always call the calculator tool.
"""

def get_chat_prompt_template(intent_type: str) -> ChatPromptTemplate:
    """
    Get the appropriate chat prompt template based on intent.
    """
    if intent_type == "qa":
        system_prompt = QA_SYSTEM_PROMPT
    elif intent_type ==  "summarization":
        system_prompt =  SUMMARIZATION_SYSTEM_PROMPT
    elif intent_type ==  "calculation":
        system_prompt = CALCULATION_SYSTEM_PROMPT
    else:
        system_prompt = QA_SYSTEM_PROMPT  # Default fallback

    return ChatPromptTemplate.from_messages([
        ("system", system_prompt),
        MessagesPlaceholder("chat_history"),
        ("human", "{input}"),
    ])


# Memory Summary Prompt
MEMORY_SUMMARY_PROMPT = """Summarize the following conversation history into a concise summary:

Focus on:
- Key topics discussed
- Documents referenced
- Important findings or calculations
- Any unresolved questions
"""
