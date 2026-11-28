from assistant.classifier import analyze
from assistant.parser import parse_ode
from assistant.plots import slope_field, solution_family
from assistant.practice import quiz
from assistant.solver import explain, run_method

HELP = """
commands:
  <ode>               analyse + solve, e.g.   y'' + 9y = 6tan(3x)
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
            else:
                explain(line)
        except Exception as e:
            print(f"error: {type(e).__name__}: {e}")


if __name__ == "__main__":
    main()