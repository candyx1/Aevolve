"""Safely render scalar author expressions as LaTeX for the existing grader.

Only arithmetic AST nodes and explicit SymPy functions/constants are supported;
no eval, arbitrary symbols, attributes, indexing, comprehensions or Python calls.
Original answers remain immutable in the authored records.
"""

import ast
import operator

import sympy as s

OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Pow: operator.pow,
}
FUNCS = {
    "sqrt": s.sqrt,
    "exp": s.exp,
    "log": s.log,
    "ln": s.log,
    "log10": lambda x: s.log(x, 10),
    "sin": s.sin,
    "cos": s.cos,
    "tan": s.tan,
    "asin": s.asin,
    "acos": s.acos,
    "atan": s.atan,
    "zeta": s.zeta,
    "abs": s.Abs,
    "Abs": s.Abs,
    "Rational": s.Rational,
}
CONSTANTS = {"pi": s.pi, "E": s.E}


def scalar_latex(text):
    raw = str(text).strip()
    if "\\" in raw:
        return raw

    def visit(n):
        if isinstance(n, ast.Constant) and type(n.value) is int:
            return s.Integer(n.value)
        if isinstance(n, ast.Constant) and type(n.value) is float:
            return s.Rational(str(n.value))
        if isinstance(n, ast.Name) and n.id in CONSTANTS:
            return CONSTANTS[n.id]
        if isinstance(n, ast.UnaryOp) and isinstance(n.op, (ast.USub, ast.UAdd)):
            return -visit(n.operand) if isinstance(n.op, ast.USub) else visit(n.operand)
        if isinstance(n, ast.BinOp) and type(n.op) in OPS:
            a, b = visit(n.left), visit(n.right)
            if isinstance(n.op, ast.Pow) and (not b.is_number or abs(b) > 100000):
                raise ValueError("Exponent outside scalar answer scope")
            return OPS[type(n.op)](a, b)
        if (
            isinstance(n, ast.Call)
            and isinstance(n.func, ast.Name)
            and n.func.id in FUNCS
            and not n.keywords
            and 1 <= len(n.args) <= 2
        ):
            return FUNCS[n.func.id](*map(visit, n.args))
        raise ValueError("Not an allowed scalar expression")

    try:
        expression = visit(ast.parse(raw.replace("^", "**"), mode="eval").body)
        if expression.is_finite is not True:
            return raw
        # Explicit natural-log and inverse-trig notation is understood by the
        # existing LaTeX grader; operatorname{acos} is not parsed consistently.
        return s.latex(expression, ln_notation=True, inv_trig_style="full")
    except (SyntaxError, ValueError, TypeError, OverflowError, ZeroDivisionError):
        return raw
