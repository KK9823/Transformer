# Small helpers for asking the user things in the terminal


def ask(prompt, default=None):
    """Ask for text. Pressing Enter returns the default (shown in [brackets])."""
    suffix = f" [{default}]" if default is not None else ""
    answer = input(f"{prompt}{suffix}: ").strip()
    if not answer and default is not None:
        return str(default)
    return answer


def ask_number(prompt, default, cast=int, min_value=None, max_value=None):
    """Ask for a number (int or float). Pressing Enter keeps the default."""
    while True:
        answer = ask(prompt, default)
        try:
            value = cast(float(answer)) if cast is int and "e" in answer.lower() else cast(answer)
        except ValueError:
            print("  Please enter a number.")
            continue
        if min_value is not None and value < min_value:
            print(f"  Please enter a number of at least {min_value}.")
            continue
        if max_value is not None and value > max_value:
            print(f"  Please enter a number of at most {max_value}.")
            continue
        return value


def ask_yes_no(prompt, default=False):
    hint = "Y/n" if default else "y/N"
    while True:
        answer = input(f"{prompt} ({hint}): ").strip().lower()
        if not answer:
            return default
        if answer in ("y", "yes"):
            return True
        if answer in ("n", "no"):
            return False
        print("  Please answer y or n.")


def choose(prompt, options):
    """Show a numbered list and return the index picked, or None if the user just presses Enter."""
    for i, option in enumerate(options, 1):
        print(f"  {i}. {option}")
    while True:
        answer = input(f"{prompt} (Enter to go back): ").strip()
        if not answer:
            return None
        if answer.isdigit() and 1 <= int(answer) <= len(options):
            return int(answer) - 1
        print(f"  Please enter a number from 1 to {len(options)}.")


def choose_many(prompt, options):
    """Pick several items, e.g. "1,3,4" or "all". Returns a list of indexes, or None to go back."""
    for i, option in enumerate(options, 1):
        print(f"  {i}. {option}")
    while True:
        answer = input(f"{prompt} (e.g. 1,3 or all, Enter to go back): ").strip().lower()
        if not answer:
            return None
        if answer == "all":
            return list(range(len(options)))
        parts = [p.strip() for p in answer.split(",") if p.strip()]
        if parts and all(p.isdigit() and 1 <= int(p) <= len(options) for p in parts):
            return sorted(set(int(p) - 1 for p in parts))
        print(f"  Please enter numbers from 1 to {len(options)}, separated by commas, or 'all'.")


def print_table(headers, rows):
    """Print rows as an aligned table."""
    widths = [max(len(str(x)) for x in col) for col in zip(headers, *rows)]
    line = "  ".join(f"{{:<{w}}}" for w in widths)
    print("  " + line.format(*headers))
    print("  " + "  ".join("-" * w for w in widths))
    for row in rows:
        print("  " + line.format(*[str(x) for x in row]))
