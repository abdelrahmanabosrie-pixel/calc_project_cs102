# Scientific calculator - Tkinter + SymPy (no classes)
# Needs: sympy numpy   (tkinter comes with Python)
import cmath
import math
import os
import re
import tkinter as tk
from tokenize import TokenError

import numpy as np
import sympy as sp
from sympy.parsing.sympy_parser import (
    convert_xor, implicit_multiplication_application, parse_expr,
    rationalize, standard_transformations)

X = sp.Symbol("x", real=True)
SPELLBOOK = standard_transformations + (
    implicit_multiplication_application, convert_xor, rationalize)
SYMBOLS = str.maketrans({"×": "*", "÷": "/", "−": "-", "π": " pi ", "√": " sqrt"})


# --- Team math functions (names kept intact, I/O adapted for GUI)

# Sine of an angle given in degrees, rounded to 10 decimals.
def Sin(x):
    x = math.radians(x)
    return round(math.sin(x), 10)


# Inverse sine in degrees, rounded to 10 decimals.
# Returns the text "math error" if x is outside [-1, 1].
def sinInverse(x):
    if x < -1 or x > 1:
        return "math error"
    angle = math.degrees(math.asin(x))
    return round(angle, 10)


# Squares a number (the exponent defaults to 2).
def power2(num, powerr=2):
    return num ** powerr


# Cubes a number (the exponent defaults to 3).
def power3(num, powerr=3):
    return num ** powerr


# Raises a number to any given power.
def powery(num, powerr):
    return num ** powerr


# Computes e raised to the power x.
def e_power(x):
    return math.e ** x


# Absolute value of a number.
def absl(number):
    return abs(number)


# Cosine of an angle given in degrees, rounded to 4 decimals.
def calculate_cos(angle_deg):
    angle_rad = math.radians(angle_deg)
    return round(math.cos(angle_rad), 4)


# Inverse cosine in degrees, rounded to 4 decimals.
# Raises an error if the ratio is outside [-1, 1].
def calculate_acos(ratio):
    if -1 <= ratio <= 1:
        angle_deg = math.degrees(math.acos(ratio))
        return round(angle_deg, 4)
    raise ValueError("Math Error: Inverse cosine only accepts numbers from -1 to 1.")


# Factorial of a whole number; raises an error for negative input.
def calculate_factorial(x):
    if x >= 0:
        return math.factorial(x)
    raise ValueError("Math Error: Factorial only works for positive whole numbers and 0.")


# Cotangent of an angle given in degrees, rounded to 4 decimals.
# Raises an error where the tangent is zero, because cot is undefined there.
def calculate_cot(angle_deg):
    angle_rad = math.radians(angle_deg)
    tan_val = math.tan(angle_rad)
    if abs(tan_val) < 1e-10:
        raise ValueError("Math Error: Cotangent is undefined at this angle.")
    return round(1 / tan_val, 4)


# Inverse cotangent in degrees, rounded to 4 decimals.
# x = 0 is handled separately (90 degrees) to avoid dividing by zero.
def calculate_acot(x):
    if x == 0:
        angle_deg = 90
    else:
        angle_deg = math.degrees(math.atan(1 / x))
    return round(angle_deg, 4)


# Reciprocal of a number (number to the power -1).
def power(number):
    return number ** -1


# The y-th root of a number, computed as number ** (1 / y).
def root(number, y):
    return number ** (1 / y)


# Cube root of a number. For negative input, Python's ** operator returns
# a complex number here, not the real cube root.
def cube_root(number):
    return number ** (1 / 3) if number < 0 else math.pow(number, 1 / 3)


# Square root of a non-negative number (math.sqrt raises an error for negatives).
def square_root(number):
    return math.sqrt(number)


# Inverse tangent, returned in degrees.
def tan_inverse(x):
    return math.degrees(math.atan(x))


# Tangent of an angle given in degrees.
# Raises an error where the cosine is zero (e.g. 90 degrees).
def tan(x):
    radians = math.radians(x)
    if abs(math.cos(radians)) < 1e-10:
        raise ValueError("Math Error: Tangent is undefined at this angle.")
    return math.tan(radians)


# Solves a polynomial inequality of degree 1 to 4 against zero.
# Builds the polynomial from its coefficients (highest power first), applies
# the chosen operator, and returns the solution as a SymPy set.
def inequality_calculator(degree, operator, coefficients):
    x = X
    if degree == 1:
        a, b = coefficients
        inq = a * x + b
    elif degree == 2:
        a, b, c = coefficients
        inq = a * x**2 + b * x + c
    elif degree == 3:
        a, b, c, d = coefficients
        inq = a * x**3 + b * x**2 + c * x + d
    elif degree == 4:
        a, b, c, d, e = coefficients
        inq = a * x**4 + b * x**3 + c * x**2 + d * x + e
    else:
        raise ValueError("error")
    rel_map = {">": inq > 0, "<": inq < 0, ">=": inq >= 0, "<=": inq <= 0}
    if operator not in rel_map:
        raise ValueError("error")
    return sp.solve_univariate_inequality(rel_map[operator], x, relational=False)


# Solves a quadratic inequality against zero, or a cubic one when d is given.
# Returns the solution as a SymPy set.
def solve_inequality(a, b, c=None, d=None, sign="<"):
    if d is not None:
        expression = a * X**3 + b * X**2 + c * X + d
    else:
        expression = a * X**2 + b * X + c
    rel_map = {
        "<": expression < 0,
        ">": expression > 0,
        "<=": expression <= 0,
        ">=": expression >= 0,
    }
    return sp.solve_univariate_inequality(rel_map[sign], X, relational=False)


# Solves ax^2 + bx + c = 0 with the quadratic formula.
# Uses cmath so complex roots work too; returns both roots as text.
def solve_quadratic(a, b, c):
    if a == 0:
        raise ValueError("Math Error: 'a' cannot be 0.")
    disc = (b**2)- (4 * a * c)
    x1 = (-b + cmath.sqrt(disc)) / (2 * a)
    x2 = (-b - cmath.sqrt(disc)) / (2 * a)
    return f"x1 = {groom_the_number(x1)}\nx2 = {groom_the_number(x2)}"


# Finds all three roots (real or complex) of a cubic equation numerically
# with NumPy, and returns them as text rounded to 4 decimals.
def solve_cubic(a, b, c, d):
    if a == 0:
        raise ValueError("Math Error: 'a' cannot be 0.")
    roots = np.roots([a, b, c, d])
    return "\n".join(f"x{i} = {groom_the_number(np.round(r, 4))}" for i, r in enumerate(roots, 1))


# Finds all four roots (real or complex) of a quartic equation numerically
# with NumPy, and returns them as text rounded to 4 decimals.
def solve_quartic(a, b, c, d, e):
    if a == 0:
        raise ValueError("Math Error: 'a' cannot be 0.")
    roots = np.roots([a, b, c, d, e])
    return "\n".join(f"x{i} = {groom_the_number(np.round(r, 4))}" for i, r in enumerate(roots, 1))


# Finds all five roots (real or complex) of a quintic equation numerically
# with NumPy, and returns them as text rounded to 4 decimals.
def solve_quintic(a, b, c, d, e, f):
    if a == 0:
        raise ValueError("Math Error: 'a' cannot be 0.")
    roots = np.roots([a, b, c, d, e, f])
    return "\n".join(f"x{i} = {groom_the_number(np.round(r, 4))}" for i, r in enumerate(roots, 1))


# Solves two linear equations in two unknowns using matrices.
# Each equation has the form a*x + b*y = c.
# Raises an error if there is no unique solution.
def solve_system_2(a1, b1, c1, a2, b2, c2):
    matrix_a = np.array([[a1, b1], [a2, b2]], dtype=float)
    vector_b = np.array([c1, c2], dtype=float)
    try:
        solution = np.linalg.solve(matrix_a, vector_b)
        return f"x = {round(float(solution[0]), 4)}\ny = {round(float(solution[1]), 4)}"
    except np.linalg.LinAlgError:
        raise ValueError("Math Error: No unique solution exists.")


# Solves three linear equations in three unknowns using matrices.
# Each equation has the form a*x + b*y + c*z = d.
# Raises an error if there is no unique solution.
def solve_system_3(a1, b1, c1, d1, a2, b2, c2, d2, a3, b3, c3, d3):
    matrix_a = np.array([[a1, b1, c1], [a2, b2, c2], [a3, b3, c3]], dtype=float)
    vector_b = np.array([d1, d2, d3], dtype=float)
    try:
        solution = np.linalg.solve(matrix_a, vector_b)
        return (f"x = {round(float(solution[0]), 4)}\n"
                f"y = {round(float(solution[1]), 4)}\n"
                f"z = {round(float(solution[2]), 4)}")
    except np.linalg.LinAlgError:
        raise ValueError("Math Error: No unique solution exists.")


# Solves a list of equations symbolically with SymPy (used for 4 unknowns).
def solve_system(equations, unknowns):
    return sp.solve(equations, unknowns)


# --- Grimoire & bridge helpers

# Limit of an expression as x approaches a point.
# The default direction "+-" checks both sides.
def limit_scout(expr, point, direction="+-"):
    return sp.limit(expr, X, point, dir=direction)


# Sum of an expression from the lower to the upper bound (sigma notation).
def sigma_hoarder(expr, lower, upper, var=X):
    return sp.summation(expr, (var, lower, upper))


# Converts a plain Python number to a SymPy one: whole numbers become Integer,
# the rest become Float. Turns the "math error" text into a real error.
def polish_the_pebble(value):
    if value == "math error":
        raise ValueError("math error")
    if value == int(value) and abs(value) < 1e15:
        return sp.Integer(int(value))
    return sp.Float(value)


# Combines two versions of an operation into one function: a numeric version
# for real numbers and a symbolic version for everything else (e.g. x).
def sorting_hat(number_function, symbol_function):
    # The combined function: checks the argument and picks which version to run.
    def chosen(a):
        if a.is_number and a.is_real:
            return polish_the_pebble(number_function(float(a)))
        return symbol_function(a)
    return chosen


# Factorial for the parser: computes it for whole numbers, rejects
# non-integers, and stays symbolic for expressions containing x.
def factorial_beast(n):
    if n.is_number:
        if not n.is_integer:
            raise ValueError("Math Error: Factorial only works for positive whole numbers and 0.")
        return sp.Integer(calculate_factorial(int(n)))
    return sp.factorial(n)


# Builds the dictionary of names the user can type (constants, functions and
# their aliases) and what each one means. With degrees=True, the trig
# functions take degrees and their inverses return degrees.
def summon_grimoire(degrees=False):
    book = {
        "x": X, "pi": sp.pi, "e": sp.E, "oo": sp.oo,
        "ln": sp.log, "log": sp.log,
        "lim": limit_scout, "limit": limit_scout,
        "sum": sigma_hoarder, "sigma": sigma_hoarder,
        "nroot": lambda n, a: root(float(a), float(n)) if (a.is_number and n.is_number) else sp.root(a, n),
        "root": lambda a, n: root(float(a), float(n)) if (a.is_number and n.is_number) else sp.root(a, n),
        "power": sorting_hat(power, lambda a: a ** -1),
        "power2": sorting_hat(power2, lambda a: power2(a)),
        "power3": sorting_hat(power3, lambda a: power3(a)),
        "powery": lambda a, b: powery(float(a), float(b)) if (a.is_number and b.is_number) else a ** b,
        "e_power": sorting_hat(e_power, lambda a: sp.E ** a),
        "exp": sorting_hat(e_power, lambda a: sp.E ** a),
    }
    for name in ("sin", "cos", "tan", "sec", "csc", "cot",
                 "sinh", "cosh", "tanh", "sech", "csch", "coth"):
        book[name] = getattr(sp, name)
        book["a" + name] = book["arc" + name] = getattr(sp, "a" + name)
    book.update({
        "abs": sorting_hat(absl, sp.Abs),
        "factorial": factorial_beast,
        "sqrt": sorting_hat(square_root, sp.sqrt),
        "cbrt": sorting_hat(cube_root, sp.cbrt),
    })
    
    if degrees:
        for name in ("sin", "cos", "tan", "sec", "csc", "cot"):
            fn, inv = getattr(sp, name), getattr(sp, "a" + name)
            book[name] = lambda a, f=fn: f(a * sp.pi / 180)
            book["a" + name] = book["arc" + name] = lambda a, f=inv: f(a) * 180 / sp.pi
        for name, team_fn in (
            ("sin", Sin), ("cos", calculate_cos), ("tan", tan),
            ("cot", calculate_cot), ("asin", sinInverse),
            ("acos", calculate_acos), ("atan", tan_inverse),
            ("acot", calculate_acot),
        ):
            alias = name.replace("a", "arc", 1) if name.startswith("a") else name
            book[name] = book[alias] = sorting_hat(team_fn, book[name])
    for alias, real in (("cosec", "csc"), ("cosech", "csch")):
        for prefix in ("", "a", "arc"):
            book[prefix + alias] = book[prefix + real]
    return book


GRIMOIRE = summon_grimoire()


# Turns the typed text into a SymPy expression: replaces calculator symbols,
# closes missing parentheses, then parses it. Raises a readable error for bad
# syntax, unknown symbols or undefined values. 'extra' lists additional
# allowed variables besides x.
def decode_potato_spell(text, extra=()):
    text = text.translate(SYMBOLS).strip()
    if not text:
        raise ValueError("Expression is empty.")
    if text.endswith("("):
        raise ValueError("Type a value inside the parentheses, e.g. csc(x)")
    text += ")" * (text.count("(") - text.count(")"))
    text = re.sub(r"(\d)(?=e)", r"\1*", text)
    try:
        expr = parse_expr(
            text,
            local_dict={**GRIMOIRE, **{str(v): v for v in extra}},
            transformations=SPELLBOOK,
        )
        strangers = expr.free_symbols - {X, *extra}
        poisoned = expr.has(sp.zoo, sp.nan)
    except (SyntaxError, TypeError, AttributeError, sp.SympifyError, TokenError, IndexError) as err:
        raise ValueError(f"Invalid syntax: check parentheses and operators.\n({err})")
    if strangers:
        raise ValueError("Unknown symbols: " + ", ".join(map(str, strangers)))
    if poisoned:
        raise ValueError("Division by zero or undefined value.")
    return expr


# Evaluates a value to 30 digits and returns it only if it is real and finite;
# otherwise raises an error.
def finite_real_or_bust(value):
    number = sp.N(value, 30)
    if not (number.is_real and number.is_finite):
        raise ValueError("Function is undefined or non-real at this point.")
    return number


# Reads the step size h from text and checks that it is a non-zero number.
def epsilon_ninja(text):
    h = decode_potato_spell(text)
    if h.free_symbols:
        raise ValueError("h must be a number.")
    if h == 0:
        raise ValueError("h cannot be zero.")
    return h


# Approximates the derivative of f at x0 using a small step h.
# Uses the central difference if central=True, otherwise the forward difference.
def slope_gremlin(f, x0, h, central=False):
    here = finite_real_or_bust(f.subs(X, x0))
    ahead = finite_real_or_bust(f.subs(X, x0 + h))
    if central:
        behind = finite_real_or_bust(f.subs(X, x0 - h))
        return sp.N((ahead - behind) / (2 * h), 12)
    return sp.N((ahead - here) / h, 12)


NUMPY_REPLACEMENTS = {
    sp.sec: lambda a: 1 / sp.cos(a),
    sp.csc: lambda a: 1 / sp.sin(a),
    sp.cot: lambda a: 1 / sp.tan(a),
    sp.sech: lambda a: 1 / sp.cosh(a),
    sp.csch: lambda a: 1 / sp.sinh(a),
    sp.coth: lambda a: 1 / sp.tanh(a),
    sp.asec: lambda a: sp.acos(1 / a),
    sp.acsc: lambda a: sp.asin(1 / a),
    sp.acot: lambda a: sp.atan(1 / a),
    sp.asech: lambda a: sp.acosh(1 / a),
    sp.acsch: lambda a: sp.asinh(1 / a),
    sp.acoth: lambda a: sp.atanh(1 / a),
}


# Rewrites functions NumPy does not have (sec, csc, cot, ...) in terms of
# ones it does have, so the expression can be plotted.
def numpy_friendly(expr):
    atoms = expr.atoms(sp.Function)
    subs_map = {}
    for fn in atoms:
        replacement = NUMPY_REPLACEMENTS.get(type(fn))
        if replacement is not None:
            subs_map[fn] = replacement(*fn.args)
    return expr.subs(subs_map) if subs_map else expr


# --- Formatting

SUPERSCRIPT = str.maketrans("0123456789-", "⁰¹²³⁴⁵⁶⁷⁸⁹⁻")
SUBSCRIPT = str.maketrans("0123456789", "₀₁₂₃₄₅₆₇₈₉")


# Formats a real or complex number as clean text with up to 10 significant
# digits. Parts smaller than 1e-9 are treated as zero.
def groom_the_number(value):
    z = complex(value)
    real = 0.0 if abs(z.real) < 1e-9 else z.real
    imag = 0.0 if abs(z.imag) < 1e-9 else z.imag

    # Formats one real value and swaps the hyphen for a proper minus sign.
    def short(v):
        return f"{v:.10g}".replace("-", "−")

    if not imag:
        return short(real)
    size = "" if abs(abs(imag) - 1) < 1e-9 else short(abs(imag))
    sign = "−" if imag < 0 else ""
    if not real:
        return f"{sign}{size}i"
    return f"{short(real)} {sign or '+'} {size}i"


# Converts a SymPy expression to readable calculator-style text, using
# superscripts and symbols such as √, π, ∞, e and ln.
def dress_up_math(expr):
    text = str(expr)
    text = re.sub(r"\d+\.\d+(e[+-]?\d+)?", lambda m: f"{float(m.group()):.10g}", text)
    text = re.sub(r"\*\*(?:\((-?\d+)\)|(\d+)(?![\d.]))",
                  lambda m: (m.group(1) or m.group(2)).translate(SUPERSCRIPT), text)
    text = text.replace("**", "^")
    text = re.sub(r"\bAbs\(([^()]*)\)", r"|\1|", text)
    text = re.sub(r"\bfactorial\((\w+)\)", r"\1!", text)
    text = re.sub(r"\ba(sin|cos|tan|sec|csc|cot)(h?)\b", r"\1\2⁻¹", text)
    for word, symbol in (("sqrt", "√"), ("pi", "π"), ("E", "e"), ("I", "i"), ("oo", "∞"),
                         ("log", "ln"), ("exp", "e^")):
        text = re.sub(rf"\b{word}\b", symbol, text)
    text = re.sub(r"(?<![\w.^/])(\d+(?:\.\d+)?)\*(?=[A-Za-zπ√(])", r"\1", text)
    text = text.replace("*", "·")
    return text.replace("-", "−")


# Describes a solution set in plain notation, e.g. "x > 2", "1 < x ≤ 3",
# "No solution" or "All real numbers". Calls itself for each part of a union.
def narrate_the_kingdom(solution):
    if solution == sp.S.Reals:
        return "All real numbers"
    if solution == sp.S.EmptySet:
        return "No solution"
    if isinstance(solution, sp.Union):
        return "\nor  ".join(narrate_the_kingdom(part) for part in solution.args)
    if isinstance(solution, sp.FiniteSet):
        return "\nor  ".join(f"x = {dress_up_math(v)}" for v in solution)
    if isinstance(solution, sp.Interval):
        low, high = solution.start, solution.end
        left = "<" if solution.left_open else "≤"
        right = "<" if solution.right_open else "≤"
        if low == -sp.oo:
            return f"x {right} {dress_up_math(high)}"
        if high == sp.oo:
            return f"x {'>' if solution.left_open else '≥'} {dress_up_math(low)}"
        return f"{dress_up_math(low)} {left} x {right} {dress_up_math(high)}"
    return dress_up_math(solution)


# --- Operations

# Runs an operation and shows any error on the display in red instead of
# letting the app crash.
def run_safely(state, action):
    try:
        action(state)
    except ZeroDivisionError:
        shout(state, "Error: division by zero.", "red")
    except Exception as err:
        shout(state, f"Error: {err}", "red")


# Reads the main input box and returns its content as a SymPy expression.
def current_f(state):
    text = state["expr"].get()
    if not text.strip():
        raise ValueError("Type an expression first.")
    return decode_potato_spell(text)


# Simplifies the typed expression and shows the result, adding a decimal
# approximation when the exact answer is not a plain number.
def do_evaluate(state):
    f = sp.simplify(current_f(state))
    if f.has(sp.zoo, sp.nan):
        raise ValueError("Division by zero or undefined value.")
    if f.has(sp.oo, -sp.oo):
        answer = f"{dress_up_math(f)}\nInfinite value"
    elif f.free_symbols or f.is_Integer:
        answer = dress_up_math(f)
    elif f.is_Float:
        answer = groom_the_number(f)
    else:
        answer = f"{dress_up_math(f)}\n≈ {groom_the_number(sp.N(f, 12))}"
    shout(state, answer)


# Shows the n-th derivative of the expression; n comes from the settings row.
def do_derivative(state):
    order = state["fields"]["n"].get().strip()
    if not order.isdigit() or int(order) < 1:
        raise ValueError("Derivative order must be a positive integer.")
    k = int(order)
    result = sp.diff(current_f(state), X, k)
    name = "f" + ("'" * k if k <= 3 else "⁽" + str(k).translate(SUPERSCRIPT) + "⁾")
    shout(state, f"{name}(x) = {dress_up_math(sp.simplify(result))}")


# Shows the approximate slope at x0, using the x0, h and Central settings.
def do_point_slope(state):
    fields = state["fields"]
    x0 = decode_potato_spell(fields["x0"].get())
    if x0.free_symbols:
        raise ValueError("x0 must be a number.")
    h = epsilon_ninja(fields["h"].get())
    central = state["central"].get()
    slope = slope_gremlin(current_f(state), x0, h, central)
    kind = "central" if central else "forward"
    shout(state, f"f'({dress_up_math(x0)}) ≈ {groom_the_number(slope)}\n({kind}, h = {groom_the_number(h)})")


# Returns the polynomial's coefficients as floats, highest power first,
# or None if the expression is not a polynomial in x with numeric coefficients.
def loot_coefficients(f):
    if X not in f.free_symbols or not f.is_polynomial(X):
        return None
    try:
        return [float(c) for c in sp.Poly(f, X).all_coeffs()]
    except TypeError:
        return None


# Solves expression = 0. Degrees 2 to 5 use the dedicated solvers, other
# polynomials use SymPy, and non-polynomials are solved over the real numbers.
def do_solve_equation(state):
    f = current_f(state)
    if X not in f.free_symbols:
        raise ValueError("Equation has no x.")
    coeffs = loot_coefficients(f)
    deg = len(coeffs) - 1 if coeffs else 0
    solvers = {
        2: solve_quadratic,
        3: solve_cubic,
        4: solve_quartic,
        5: solve_quintic,
    }
    if deg in solvers:
        answer = solvers[deg](*coeffs)
    elif f.is_polynomial(X):
        poly = sp.Poly(f, X)
        roots = sp.solve(f, X) if deg == 1 else poly.nroots(n=10)
        answer = "\n".join(f"x{i} = {dress_up_math(r)}" for i, r in enumerate(roots, 1)) or "No real solutions"
    else:
        answer = narrate_the_kingdom(sp.solveset(f, X, domain=sp.S.Reals))
    shout(state, f"{dress_up_math(f)} = 0\n\n{answer}")


# Solves the expression compared with 0 using the selected sign, choosing the
# solver by degree and falling back to SymPy for anything else.
def do_solve_inequality(state):
    f, sign = current_f(state), state["sign"].get()
    coeffs = loot_coefficients(f)
    deg = len(coeffs) - 1 if coeffs else 0
    if deg == 2:
        answer = solve_inequality(*coeffs, sign=sign)
    elif deg == 3 and sign == ">":
        answer = solve_inequality(*coeffs, sign=">")
    elif deg in (1, 3, 4):
        answer = inequality_calculator(deg, sign, coeffs)
    else:
        rel = {">": sp.StrictGreaterThan, "<": sp.StrictLessThan,
               ">=": sp.GreaterThan, "<=": sp.LessThan}[sign](f, 0)
        answer = sp.solve_univariate_inequality(rel, X, relational=False)
    symbol = {">": ">", "<": "<", ">=": "≥", "<=": "≤"}[sign]
    shout(state, f"{dress_up_math(f)} {symbol} 0\n\n{narrate_the_kingdom(answer)}")


# Reads one equation per line and solves the linear system in x, y, z and t.
# Systems of 2, 3 or 4 equations with as many unknowns use the dedicated
# solvers; all other sizes use SymPy's linsolve.
def do_solve_system(state):
    unknowns = sp.symbols("x y z t", real=True)
    equations = []
    for line in state["system"].get("1.0", "end").splitlines():
        if not line.strip():
            continue
        if line.count("=") != 1:
            raise ValueError(f"Each line must contain exactly one '=': {line}")
        left, right = (decode_potato_spell(side, unknowns) for side in line.split("="))
        equations.append(left - right)
    if not equations:
        raise ValueError("Enter equations first.")
    used = [v for v in unknowns if any(v in eq.free_symbols for eq in equations)]
    if not used:
        raise ValueError("No unknowns in equations.")
    matrix_a, vector_b = sp.linear_eq_to_matrix(equations, used)
    size = len(used)
    if size == len(equations) == 2:
        vals = [float(n) for i in range(2) for n in (*matrix_a.row(i), vector_b[i])]
        answer = solve_system_2(*vals)
    elif size == len(equations) == 3:
        vals = [float(n) for i in range(3) for n in (*matrix_a.row(i), vector_b[i])]
        answer = solve_system_3(*vals)
    elif size == len(equations) == 4:
        res = solve_system(equations, used)
        if not res:
            raise ValueError("Math Error: No unique solution exists.")
        answer = "\n".join(f"{v} = {dress_up_math(val)}" for v, val in res.items())
    else:
        sol = sp.linsolve(equations, used)
        if sol == sp.S.EmptySet:
            raise ValueError("System has no solution.")
        values = next(iter(sol))
        answer = "\n".join(f"{v} = {dress_up_math(val)}" for v, val in zip(used, values))
    shout(state, answer)


# --- UI (Tkinter)

BG, LCD, INK, KEY, NUM = "#21242b", "#d4e3de", "#0d1214", "#4a4f5e", "#383b47"
YELLOW, PURPLE, ORANGE, GREEN, WHITE = "#f7c233", "#7566bf", "#ed9952", "#1f8c61", "#ffffff"


# Shows a message on the output display; red is used for errors.
def shout(state, message, color="white"):
    state["output"].config(text=str(message), fg="#b30d0d" if color == "red" else INK)


# Inserts text at the cursor in the active box, then moves the cursor back
# by 'back' characters (e.g. to land inside the parentheses).
def press(state, chunk, back=0):
    box = state["active"]
    box.insert("insert", chunk)
    if back:
        nudge_the_caret(state, -back)
    box.focus_set()


# Moves the cursor in the active box by 'step' characters
# (negative = left, positive = right).
def nudge_the_caret(state, step):
    box = state["active"]
    if box is state["system"]:
        box.mark_set("insert", f"insert{step:+d}c")
    else:
        box.icursor(max(box.index("insert") + step, 0))
    box.focus_set()


# Deletes the character just before the cursor in the active box.
def backspace(state):
    box = state["active"]
    if box is state["system"]:
        box.delete("insert-1c")
    elif box.index("insert") > 0:
        box.delete(box.index("insert") - 1)


# Clears the inputs and the output, restores the default settings, and
# returns focus to the main box of the current mode.
def wipe_tape(state):
    state["expr"].delete(0, "end")
    state["system"].delete("1.0", "end")
    for name, default in (("n", "1"), ("x0", "1"), ("h", "0.000001")):
        state["fields"][name].delete(0, "end")
        state["fields"][name].insert(0, default)
    shout(state, "")
    state["active"] = state["system" if state["system_mode"] else "expr"]
    state["active"].focus_set()

# Picks a round grid spacing (1, 2, 5 or 10 times a power of ten) that keeps
# grid lines at least about 60 pixels apart at the current zoom.
def nice_step(scale):
    raw = 60 / scale
    power_ten = 10 ** np.floor(np.log10(raw))
    return float(next(m * power_ten for m in (1, 2, 5, 10) if m * power_ten >= raw))


# Redraws the whole graph: grid lines, number labels, axes and the curve.
# The curve is split where it is undefined, non-real, far off screen or jumps
# sharply, so asymptotes are not joined by a line.
def redraw(state):
    board, view = state["board"], state["view"]
    width, height, scale = board.winfo_width(), board.winfo_height(), view["scale"]
    ox, oy = width / 2 - view["cx"] * scale, height / 2 + view["cy"] * scale
    step = nice_step(scale)
    board.delete("all")
    for k in range(int(np.ceil(-ox / scale / step)), int(np.floor((width - ox) / scale / step)) + 1):
        at = ox + k * step * scale
        board.create_line(at, 0, at, height, fill="#333844")
        board.create_text(at + 2, min(max(oy, 0), height - 14), text=f"{k * step:g}", fill=WHITE, anchor="nw")
    for k in range(int(np.ceil((oy - height) / scale / step)), int(np.floor(oy / scale / step)) + 1):
        at = oy - k * step * scale
        board.create_line(0, at, width, at, fill="#333844")
        if k:
            board.create_text(min(max(ox, 0), width - 30) + 3, at, text=f"{k * step:g}", fill=WHITE, anchor="w")
    board.create_line(ox, 0, ox, height, fill=WHITE, width=2)
    board.create_line(0, oy, width, oy, fill=WHITE, width=2)
    if state["magic"] is None:
        return
    px = np.arange(width + 1)
    xs = (px - ox) / scale
    with np.errstate(all="ignore"):
        raw = np.broadcast_to(np.asarray(state["magic"](xs.astype(complex)), complex), xs.shape)
    py = oy - np.where(np.abs(raw.imag) < 1e-9, raw.real, np.nan) * scale
    trail = []
    for a, b in zip(px, py):
        inside = np.isfinite(b) and -height <= b <= 2 * height
        jumped = bool(trail) and inside and abs(b - trail[-1]) > height * 0.7
        if not inside or jumped:
            if len(trail) >= 4:
                board.create_line(*trail, fill="#4dd9ff", width=2)
            trail = []
        if inside:
            trail += [float(a), float(b)]
    if len(trail) >= 4:
        board.create_line(*trail, fill="#4dd9ff", width=2)


# Multiplies the graph scale by a factor, within fixed limits, and redraws.
def zoom(state, factor):
    state["view"]["scale"] = min(max(state["view"]["scale"] * factor, 1e-3), 1e6)
    redraw(state)


# Pans the graph with the pointer. With start=True it only records the
# starting position.
def drag(state, event, start=False):
    view = state["view"]
    if not start:
        old_x, old_y = state["finger"]
        view["cx"] -= (event.x - old_x) / view["scale"]
        view["cy"] += (event.y - old_y) / view["scale"]
        redraw(state)
    state["finger"] = (event.x, event.y)


# Resets the graph to the origin and the default zoom.
def home_view(state):
    state["view"].update(cx=0.0, cy=0.0, scale=32)
    redraw(state)


# Factorial for plotting: applies the gamma function to a whole array so the
# curve is also defined between whole numbers.
def factorial_on_parchment(values):
    # Factorial of a single value; returns NaN where it is undefined or too large.
    def one(v):
        try:
            return math.gamma(v.real + 1)
        except (ValueError, OverflowError):
            return math.nan
    return np.vectorize(one, otypes=[float])(values)


# Converts the expression to a fast NumPy function, tests it once, then opens
# the graph screen and draws it.
def do_plot(state):
    f = current_f(state)
    magic = sp.lambdify(X, numpy_friendly(f), [{"factorial": factorial_on_parchment}, "numpy"])
    with np.errstate(all="ignore"):
        magic(np.array([0.5 + 0j]))
    state["magic"] = magic
    state["graph"].place(x=0, y=0, relwidth=1, relheight=1)
    state["graph"].lift()
    state["graph"].update_idletasks()
    redraw(state)


# Creates a button from a coloured Label that runs 'action' when clicked.
def forge_button(parent, text, action, color=KEY, ink=WHITE, size=12):
    label = tk.Label(parent, text=text, bg=color, fg=ink, font=("Menlo", size))
    label.bind("<Button-1>", lambda event: action())
    return label


# Builds the whole window (display, settings, keypad and graph screen),
# connects every button to its action, and returns the window.
def build_screen():
    root = tk.Tk()
    root.title("Calculator")
    root.configure(bg=BG)
    if "ANDROID_ROOT" in os.environ:
        root.attributes("-fullscreen", True)
    else:
        root.geometry("360x740")
        root.resizable(False, False)

    state = {"magic": None, "view": {"cx": 0.0, "cy": 0.0, "scale": 32}, "finger": (0, 0),
             "shift": False, "system_mode": False, "degrees": False}
    status = tk.Label(root, bg=BG, fg=WHITE, anchor="w", font=("Menlo", 9))
    status.pack(fill="x", padx=6)

    # Updates the status bar: SHIFT, DEG or RAD, and SYSTEM.
    def wave_flags():
        flags = [("SHIFT", state["shift"]), ("DEG" if state["degrees"] else "RAD", True),
                 ("SYSTEM", state["system_mode"])]
        status.config(text="   ".join(name for name, on in flags if on))

    lcd = tk.Frame(root, bg=LCD, padx=8, pady=6)
    lcd.pack(fill="both", expand=True, padx=6)
    style = {"bg": LCD, "fg": INK, "insertbackground": "red", "relief": "flat", "highlightthickness": 0}
    expr = state["expr"] = tk.Entry(lcd, font=("Menlo", 20), **style)
    system = state["system"] = tk.Text(lcd, font=("Menlo", 16), height=4, width=1, **style)
    system.insert("1.0", "x+y=3\nx−y=1")
    expr.pack(fill="x")

    settings = tk.Frame(lcd, bg=LCD)
    state["fields"] = {}
    for name, default, width in (("n", "1", 3), ("x0", "1", 4), ("h", "0.000001", 8)):
        tk.Label(settings, text=name, bg=LCD, fg=INK).pack(side="left")
        field = state["fields"][name] = tk.Entry(settings, width=width, font=("Menlo", 11), **style)
        field.insert(0, default)
        field.pack(side="left", padx=4)
    central = state["central"] = tk.BooleanVar(value=True)
    tk.Checkbutton(settings, text="Central", variable=central, bg=LCD, fg=INK).pack(side="left")

    output = state["output"] = tk.Label(lcd, bg=LCD, fg=INK, font=("Menlo", 15), justify="right",
                                        anchor="se", wraplength=320, width=1, height=1)
    output.pack(side="bottom", fill="both", expand=True)

    state["active"] = expr
    for box in (expr, system, *state["fields"].values()):
        box.bind("<FocusIn>", lambda event: state.update(active=event.widget))
    expr.focus_set()

    # Wraps an operation as a button action that reports errors safely.
    def unleash(fn):
        return lambda: run_safely(state, fn)

    # Creates a button action that types the given text into the active box.
    def feed(chunk, back=0):
        return lambda: press(state, chunk, back)

    # Runs the main calculation: solves the system in SYSTEM mode, otherwise
    # evaluates the expression.
    def cast_spell():
        run_safely(state, do_solve_system if state["system_mode"] else do_evaluate)

    # Switches between the single-expression box and the equation-system box.
    def swap_dungeon():
        state["system_mode"] = not state["system_mode"]
        old, new = (expr, system) if state["system_mode"] else (system, expr)
        old.pack_forget()
        new.pack(side="top", fill="x", before=output)
        state["active"] = new
        new.focus_set()
        wave_flags()

    # Shows or hides the settings row (n, x0, h and Central).
    def peek_toolbox():
        if settings.winfo_ismapped():
            settings.pack_forget()
            state["active"] = system if state["system_mode"] else expr
        else:
            settings.pack(side="bottom", fill="x", before=output)

    # Switches between degrees and radians and rebuilds the function dictionary.
    def flip_compass():
        state["degrees"] = not state["degrees"]
        GRIMOIRE.update(summon_grimoire(state["degrees"]))
        wave_flags()

    # Turns SHIFT on or off.
    def charm_shift():
        state["shift"] = not state["shift"]
        wave_flags()

    funcs = ("sinh cosh tanh asinh acosh atanh sec csc cot asec acsc acot sech csch coth asech acsch "
             "acoth factorial cbrt power2 power3 powery e_power power root lim sum").split()
    menu = tk.Menu(root, tearoff=0)
    for name in funcs:
        menu.add_command(label=name, command=feed(f"{name}()", 1))
    sign = state["sign"] = tk.StringVar(value=">")

    # Cycles the inequality sign: >, <, >=, <=.
    def spin_the_sign():
        signs = (">", "<", ">=", "<=")
        sign.set(signs[(signs.index(sign.get()) + 1) % 4])

    function_rows = [
        [("SHIFT", charm_shift), ("←", lambda: nudge_the_caret(state, -1)), ("→", lambda: nudge_the_caret(state, 1)),
         ("MODE", peek_toolbox), ("DEG", flip_compass), ("SYS", swap_dungeon)],
        [("CALC", cast_spell, "SOLVE", unleash(do_solve_equation)), ("d/dx", unleash(do_derivative), "SLOPE", unleash(do_point_slope)),
         ("x⁻¹", feed("^(−1)"), "fact", feed("factorial()", 1)), ("GRAPH", unleash(do_plot), "INEQ", unleash(do_solve_inequality)),
         (">", spin_the_sign), ("f(x)", lambda: menu.post(*root.winfo_pointerxy()))],
        [("ⁿ√", feed("nroot(,)", 2), "³√", feed("cbrt()", 1)), ("√", feed("√()", 1)), ("x²", feed("^2"), "x³", feed("^3")),
         ("xⁿ", feed("^()", 1)), ("log", feed("log(,10)", 4), "eˣ", feed("e_power()", 1)), ("ln", feed("ln()", 1))],
        [("Abs", feed("abs()", 1)), ("x", feed("x"), "y", feed("y")), ("z", feed("z"), "t", feed("t")),
         ("sin", feed("sin()", 1), "sinh", feed("sinh()", 1)),
         ("cos", feed("cos()", 1), "cosh", feed("cosh()", 1)),
         ("tan", feed("tan()", 1), "tanh", feed("tanh()", 1))],
        [("lim x→", feed("lim(,)", 2), "Σ", feed("sum(,,)", 3)),
         ("(", feed("(")), (")", feed(")")), ("π", feed("π"), "e", feed("e")),
         ("=", feed("=")), (",", feed(",")),
         ("↵", lambda: press(state, "\n") if state["active"] is system else None)],
    ]
    number_rows = [
        [("7", feed("7")), ("8", feed("8")), ("9", feed("9")), ("DEL", lambda: backspace(state)), ("AC", lambda: wipe_tape(state))],
        [("4", feed("4")), ("5", feed("5")), ("6", feed("6")), ("×", feed("×")), ("÷", feed("÷"))],
        [("1", feed("1")), ("2", feed("2")), ("3", feed("3")), ("+", feed("+")), ("−", feed("−"))],
        [("0", feed("0")), (".", feed(".")), ("^", feed("^")), ("x", feed("x")), ("=", cast_spell)],
    ]
    special = {"SHIFT": YELLOW, "DEL": ORANGE, "AC": ORANGE, "GRAPH": GREEN}
    bricks = []

    # Creates one row of keypad buttons from a list of cells. Each cell holds a
    # label and an action, plus an optional SHIFT label and SHIFT action.
    def lay_bricks(cells, size, color):
        line = tk.Frame(root, bg=BG)
        line.pack(fill="x", padx=3)
        for column, (text, action, *shift) in enumerate(cells):
            # Handles a click on a key: runs its normal or SHIFT action, turns SHIFT off
            # afterwards, and refreshes the status bar and key labels.
            def poke(action=action, shift=shift, text=text):
                chosen = shift[1] if state["shift"] and shift else action
                if text != "SHIFT":
                    state["shift"] = False
                chosen()
                wave_flags()
                repaint_bricks()

            bg = special.get(text, color)
            ink = INK if bg == YELLOW else WHITE
            key = forge_button(line, text, poke, color=bg, ink=ink, size=size)
            key.pack(side="left", fill="both", expand=True, padx=2, pady=2, ipady=10)
            bricks.append((key, text, shift[0] if shift else None, color, column))

    # Updates every key's label and colour to match the current SHIFT state.
    def repaint_bricks():
        for key, text, shift_text, base_color, _ in bricks:
            label = shift_text if state["shift"] and shift_text else text
            bg = special.get(label, PURPLE if state["shift"] and shift_text else base_color)
            key.config(text=label, bg=bg, fg=INK if bg == YELLOW else WHITE)

    for cells in function_rows:
        lay_bricks(cells, 11, KEY)
    for cells in number_rows:
        lay_bricks(cells, 13, NUM)

    graph = state["graph"] = tk.Frame(root, bg=BG)
    board = state["board"] = tk.Canvas(graph, bg=BG, highlightthickness=0)
    board.pack(fill="both", expand=True)
    board.bind("<Configure>", lambda event: redraw(state))
    board.bind("<ButtonPress-1>", lambda event: drag(state, event, start=True))
    board.bind("<B1-Motion>", lambda event: drag(state, event))
    board.bind("<MouseWheel>", lambda event: zoom(state, 1.25 if event.delta > 0 else 0.8))

    tray = tk.Frame(graph, bg=BG)
    tray.pack(fill="x", padx=4, pady=4)
    for label, fn in (("+", lambda: zoom(state, 1.5)),
                      ("−", lambda: zoom(state, 1 / 1.5)),
                      ("Origin", lambda: home_view(state)),
                      ("Back", lambda: graph.place_forget())):
        btn = forge_button(tray, label, fn, color=KEY, size=12)
        btn.pack(side="left", fill="x", expand=True, padx=2, ipady=8)

    wave_flags()
    return root


if __name__ == "__main__":
    build_screen().mainloop()