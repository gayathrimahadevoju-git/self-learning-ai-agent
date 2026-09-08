def calculator(expression):
    try:
        # Allow only basic mathematical characters
        allowed = "0123456789+-*/(). "

        if not all(char in allowed for char in expression):
            return "Invalid mathematical expression."

        result = eval(expression, {"__builtins__": None}, {})
        return str(result)

    except Exception:
        return "Sorry, I couldn't calculate that."
from datetime import datetime


def calculator(expression):
    try:
        allowed = "0123456789+-*/(). "

        if not all(char in allowed for char in expression):
            return "Invalid mathematical expression."

        result = eval(expression, {"__builtins__": None}, {})
        return str(result)

    except Exception:
        return "Sorry, I couldn't calculate that."


def get_current_time():
    return datetime.now().strftime("%I:%M:%S %p")