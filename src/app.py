from assistant.classifier import analyze
from assistant.parser import parse_ode
from assistant.plots import slope_field, solution_family
from assistant.practice import quiz
from assistant.solver import explain, run_method

HELP = """
commands:
  <ode>               analyse, choose methods, solve, e.g.   y'' + 9y = 6tan(3x)
  all <ode>           solve with every method that fits (no prompt)
  plot <ode>          slope field (1st order) or family of solutions (higher order)
  practice [n]        n random questions (default 3)
  help                this text
  quit
syntax: y, y', y'' ...   ^ for powers   2x means 2*x   e^x or exp(x)
"""


def plot(text):
    A = analyze(parse_ode(text))
    if A.order == 1 and A.G is not None:
        slope_field(A.G)
    elif A.methods:
        names = [m for m, _ in A.methods]
        best = next((m for m in ("undetermined", "variation") if m in names), names[0])
        solution_family(run_method(best, A)[0])
    else:
        print("don't know how to plot that one yet")


def choose_methods(text):
    A = analyze(parse_ode(text))
    if len(A.methods) <= 1:
        return None
    print("Methods that fit:")
    for i, (name, reason) in enumerate(A.methods, 1):
        print(f"  {i}. {name:<20} {reason}")
    pick = input("Choose (e.g. 1,3 - Enter for all): ").strip()
    if not pick:
        return None
    idx = {int(p) for p in pick.replace(",", " ").split()}
    return [name for i, (name, _) in enumerate(A.methods, 1) if i in idx]


def main():
    print("ODE study assistant - type 'help'")
    while True:
        try:
            line = input("\node> ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not line:
            continue
        cmd, _, rest = line.partition(" ")
        try:
            if cmd in ("quit", "exit", "q"):
                break
            elif cmd == "help":
                print(HELP)
            elif cmd == "plot":
                plot(rest)
            elif cmd == "practice":
                quiz(int(rest) if rest else 3)
            elif cmd == "all":
                explain(rest)
            else:
                explain(line, methods=choose_methods(line))
        except Exception as e:
            print(f"error: {type(e).__name__}: {e}")


if __name__ == "__main__":
    main()