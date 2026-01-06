from src.tools import ToolLogger, create_calculator_tool

def test_calculator_safe_expression():
    logger = ToolLogger(logs_dir="./tmp_logs")
    calc = create_calculator_tool(logger)
    out = calc.run("2 + 2 * 3")  # tools return a Runnable, use .run for sync call
    assert out == "8"
    # A second expression with parentheses and power
    out2 = calc.run("(5 - 3) ** 3")
    assert out2 == "8"
    # Logs should have entries
    assert len(logger.get_logs()) >= 2
    assert logger.get_logs()[-1]["tool_name"] == "calculator"


def test_calculator_unsafe_expression():
    logger = ToolLogger(logs_dir="./tmp_logs")
    calc = create_calculator_tool(logger)
    # Disallow names/calls
    out = calc.run("__import__('os').system('echo unsafe')")  # expect unsafe
    assert "Unsafe or invalid expression" in out
    # Disallow attribute access
    out2 = calc.run("(1).__class__")
    assert "Unsafe or invalid expression" in out2
