#!/usr/bin/env python3
"""
Evolving Prisoner's Dilemma strategies with a genetic algorithm
================================================================

A small, readable re-creation of Robert Axelrod's (1987) "changing
environment" experiment, as described in Chapter 1 of Melanie Mitchell's
*An Introduction to Genetic Algorithms*:

  * Each strategy remembers the last 3 games and is stored as a 70-letter
    string of C's and D's: 64 letters say what to do after each possible
    3-game history, and 6 letters describe an imaginary history to start from.
  * Every generation, each of the 20 strategies plays an iterated game
    against the other 19 and against itself. Its fitness is its average score.
  * Fitter strategies get more offspring (selection), offspring mix their
    parents' strings (crossover), and a few letters flip at random (mutation).

When the strategies play each other, the book's story is that defection
spreads first, then TIT FOR TAT-like "reciprocators" appear and cooperation
takes over. Runs differ -- in some, cooperation never fully recovers, and in
others the strategies cooperate with each other without being able to resist
a pure defector. Comparing runs is part of the lesson.

    python axelrod_ga.py                               # one run (seed 16), generation by generation
    python axelrod_ga.py --seed 34                     # another run: cooperation, invasion, recovery
    python axelrod_ga.py --runs 40 --plot results.png  # 40 independent runs + a chart
    python axelrod_ga.py --crossover-rate 0            # Mitchell's follow-up: no crossover
    python axelrod_ga.py --opponents fixed --runs 40   # experiment 1: 8 fixed opponents

Only the standard library is needed; matplotlib is needed only for --plot.
"""

import argparse
import random
import statistics

# ---------------------------------------------------------------------------
# 1. The game
# ---------------------------------------------------------------------------

# Payoffs from Mitchell's figure 1.3, as (my points, opponent's points).
PAYOFF = {
    ("C", "C"): (3, 3),
    ("C", "D"): (0, 5),
    ("D", "C"): (5, 0),
    ("D", "D"): (1, 1),
}

# One game's outcome, seen from one player's side as (my move, their move),
# is numbered in Mitchell's order: CC = 0, CD = 1, DC = 2, DD = 3.
OUTCOME = {"CC": 0, "CD": 1, "DC": 2, "DD": 3}

MEMORY = 3                                # games each strategy remembers (try 1 or 2)
TABLE_SIZE = 4 ** MEMORY                  # 64 possible 3-game histories
GENOME_LENGTH = TABLE_SIZE + 2 * MEMORY   # 64 + 6 = 70 letters
ROUNDS = 151                              # moves in one iterated game


# ---------------------------------------------------------------------------
# 2. Reading a strategy string
# ---------------------------------------------------------------------------
#
# A 3-game history becomes a "case number" from 0 to 63 by reading the
# three outcomes as digits in base 4, oldest game first:
#
#     CC CC CC  ->  0    (Mitchell's case 1)
#     CC CC CD  ->  1    (case 2)
#     CC CC DC  ->  2    (case 3)
#     ...
#     DD DD DD  ->  63   (case 64)
#
# Python counts from 0, so the book's case k is position k-1 in the string.
# The letter at that position is the strategy's next move.
#
# After each game, the newest outcome is shifted in and the oldest drops out:
#     case = (case * 4 + newest_outcome) % 64


def starting_case(genome):
    """Case number of the imaginary 3-game history stored in letters 65-70."""
    case = 0
    for game in range(MEMORY):
        start = TABLE_SIZE + 2 * game
        case = case * 4 + OUTCOME[genome[start:start + 2]]
    return case


def play(a, b, rounds=ROUNDS):
    """Play an iterated game between strategy strings a and b.

    Returns (a's total points, b's total points, number of C moves made).
    """
    case_a, case_b = starting_case(a), starting_case(b)
    score_a = score_b = cooperations = 0
    for _ in range(rounds):
        move_a, move_b = a[case_a], b[case_b]
        points_a, points_b = PAYOFF[(move_a, move_b)]
        score_a += points_a
        score_b += points_b
        cooperations += (move_a == "C") + (move_b == "C")
        # Each player records the game from its own point of view.
        case_a = (case_a * 4 + OUTCOME[move_a + move_b]) % TABLE_SIZE
        case_b = (case_b * 4 + OUTCOME[move_b + move_a]) % TABLE_SIZE
    return score_a, score_b, cooperations


# ---------------------------------------------------------------------------
# 3. Hand-written strategies, for comparison and testing
# ---------------------------------------------------------------------------

ALWAYS_COOPERATE = "C" * GENOME_LENGTH
ALWAYS_DEFECT = "D" * GENOME_LENGTH

# TIT FOR TAT copies the opponent's move in the most recent game. The most
# recent outcome is the last base-4 digit of the case number, and the
# opponent defected in CD (1) and DD (3) -- exactly when the case number is
# odd. Its imaginary starting history is all C, so it opens by cooperating.
TIT_FOR_TAT = ("".join("D" if case % 2 else "C" for case in range(TABLE_SIZE))
               + "C" * 2 * MEMORY)


def strategy_from_rule(rule, last_start_game="CC"):
    """Build a strategy string from a readable rule.

    `rule(history)` gets the remembered games, oldest first, as a list of
    (my move, their move) pairs and returns "C" or "D". The imaginary
    starting history is all CC except its most recent game, which is
    `last_start_game` -- that is what decides the very first move.
    Works for any MEMORY, so you can change MEMORY above and rerun.
    """
    pairs = ["CC", "CD", "DC", "DD"]
    table = ""
    for case in range(TABLE_SIZE):
        history = [pairs[case // 4 ** (MEMORY - 1 - k) % 4] for k in range(MEMORY)]
        table += rule(history)
    return table + "CC" * (MEMORY - 1) + last_start_game


# Eight classic strategies used as the fixed "environment" in experiment 1.
# Axelrod used eight entries from his second tournament; their exact rules
# aren't given in Mitchell's book, so these well-known strategies stand in.
FIXED_OPPONENTS = {
    "ALWAYS COOPERATE": ALWAYS_COOPERATE,
    "ALWAYS DEFECT": ALWAYS_DEFECT,
    # Alternates C, D, C, D... (starts with C because its imaginary last move was D)
    "ALTERNATOR": strategy_from_rule(lambda h: "C" if h[-1][0] == "D" else "D", "DC"),
    # Only defects after the opponent defects twice in a row
    "TIT FOR TWO TATS": strategy_from_rule(
        lambda h: "D" if all(t == "D" for _, t in h[-2:]) else "C"),
    # TIT FOR TAT that opens with a defection
    "SUSPICIOUS TIT FOR TAT": strategy_from_rule(lambda h: h[-1][1], "CD"),
    # Once the opponent defects, defects forever (its own D keeps it defecting)
    "GRUDGER": strategy_from_rule(
        lambda h: "D" if h[-1][0] == "D" or any(t == "D" for _, t in h) else "C"),
    # Win-stay, lose-shift: cooperate after CC or DD, defect after CD or DC
    "PAVLOV": strategy_from_rule(lambda h: "C" if h[-1][0] == h[-1][1] else "D"),
    # Defects if the opponent defected in any remembered game
    "HARD TIT FOR TAT": strategy_from_rule(
        lambda h: "D" if any(t == "D" for _, t in h) else "C"),
}


def is_reciprocator(genome):
    """A rough test for 'TIT FOR TAT in spirit'.

    The strategy must (1) keep up cooperation with TIT FOR TAT, scoring at
    least 2.5 points per move against it (3 = cooperating every move), and
    (2) refuse to be exploited, scoring at least 0.9 per move against
    ALWAYS DEFECT -- i.e. being suckered on no more than about 1 move in 10.
    """
    with_tft, _, _ = play(genome, TIT_FOR_TAT)
    against_alld, _, _ = play(genome, ALWAYS_DEFECT)
    return with_tft / ROUNDS >= 2.5 and against_alld / ROUNDS >= 0.9


def check_encoding():
    """Quick sanity checks that the encoding and scoring behave as the book says."""
    assert len(TIT_FOR_TAT) == GENOME_LENGTH
    assert all(len(g) == GENOME_LENGTH for g in FIXED_OPPONENTS.values())
    reward = PAYOFF[("C", "C")][0]       # 3: both cooperate
    temptation = PAYOFF[("D", "C")][0]   # 5: you defect, they cooperate
    sucker = PAYOFF[("C", "D")][0]       # 0: you cooperate, they defect
    punishment = PAYOFF[("D", "D")][0]   # 1: both defect
    # Two TIT FOR TATs cooperate forever.
    assert play(TIT_FOR_TAT, TIT_FOR_TAT)[:2] == (reward * ROUNDS, reward * ROUNDS)
    # TIT FOR TAT is suckered once by ALWAYS DEFECT, then defects back.
    assert play(TIT_FOR_TAT, ALWAYS_DEFECT)[:2] == (
        sucker + punishment * (ROUNDS - 1), temptation + punishment * (ROUNDS - 1))
    # ALWAYS DEFECT exploits ALWAYS COOPERATE every move.
    assert play(ALWAYS_DEFECT, ALWAYS_COOPERATE)[:2] == (temptation * ROUNDS, sucker * ROUNDS)


# ---------------------------------------------------------------------------
# 4. The genetic algorithm
# ---------------------------------------------------------------------------

def random_strategy(rng):
    return "".join(rng.choice("CD") for _ in range(GENOME_LENGTH))


def evaluate(population):
    """Round robin: every strategy plays every other one, and itself.

    Returns each strategy's fitness (average points per move, so 0 to 5)
    and the share of all moves this generation that were C.
    """
    n = len(population)
    totals = [0] * n
    cooperations = moves = 0
    for i in range(n):
        for j in range(i, n):
            score_i, score_j, coop = play(population[i], population[j])
            totals[i] += score_i
            if i != j:                 # the game against itself counts once
                totals[j] += score_j
            cooperations += coop
            moves += 2 * ROUNDS
    games_each = n                     # n - 1 opponents plus itself
    fitness = [t / (games_each * ROUNDS) for t in totals]
    return fitness, cooperations / moves


def score_against_fixed(genome):
    """Average points per move against the eight fixed opponents (experiment 1)."""
    return sum(play(genome, opp)[0] for opp in FIXED_OPPONENTS.values()) / (
        len(FIXED_OPPONENTS) * ROUNDS)


def evaluate_fixed(population):
    """Experiment 1: every strategy plays the same eight fixed opponents.

    The opponents never change, so this is an ordinary optimization problem
    with a static fitness landscape. Returns the same pair as evaluate().
    """
    fitness, cooperations, moves = [], 0, 0
    for genome in population:
        total = 0
        for opp in FIXED_OPPONENTS.values():
            mine, _, coop = play(genome, opp)
            total += mine
            cooperations += coop
            moves += 2 * ROUNDS
        fitness.append(total / (len(FIXED_OPPONENTS) * ROUNDS))
    return fitness, cooperations / moves


def select_parents(population, fitness, rng, strength=1.0):
    """Fitness-proportionate selection with sigma scaling.

    A strategy's expected number of offspring is
        1 + strength * (its fitness - mean fitness) / standard deviation,
    so with strength 1 an average strategy expects 1 child, one a standard
    deviation above average expects 2, and one a standard deviation below
    expects (almost) none -- the scheme Axelrod used. Mitchell's chapter 5
    describes a gentler version, strength 0.5. Scaling by the spread keeps
    the selection pressure steady whether the population is varied or
    nearly uniform.
    """
    mean = statistics.fmean(fitness)
    sd = statistics.pstdev(fitness)
    if sd == 0:
        weights = [1.0] * len(fitness)
    else:
        weights = [max(1 + strength * (f - mean) / sd, 0.05) for f in fitness]
    return rng.choices(population, weights=weights, k=len(population))


def crossover(mum, dad, rate, rng):
    """Single-point crossover: cut both strings at one random point, swap tails."""
    if rng.random() >= rate:
        return mum, dad
    point = rng.randrange(1, GENOME_LENGTH)
    return mum[:point] + dad[point:], dad[:point] + mum[point:]


def mutate(genome, rate, rng):
    """Flip each letter (C <-> D) with a small probability."""
    flip = {"C": "D", "D": "C"}
    return "".join(flip[ch] if rng.random() < rate else ch for ch in genome)


def run(generations=50, pop_size=20, crossover_rate=0.7,
        mutation_rate=0.5 / GENOME_LENGTH, selection_strength=1.0,
        opponents="each-other", seed=0, verbose=True):
    """Evolve one population. Returns (per-generation stats, final population, final fitness).

    opponents="each-other": strategies play each other (experiment 2, coevolution).
    opponents="fixed":      strategies play eight fixed opponents (experiment 1).
    """
    evaluate_population = evaluate_fixed if opponents == "fixed" else evaluate
    rng = random.Random(seed)
    population = [random_strategy(rng) for _ in range(pop_size)]
    stats = []

    if verbose:
        print(f"{'gen':>3}  {'avg score':>9}  {'cooperation':>11}  {'reciprocators':>13}")

    for gen in range(generations + 1):
        fitness, coop_rate = evaluate_population(population)
        recip_share = sum(map(is_reciprocator, population)) / pop_size
        stats.append({"generation": gen,
                      "avg_score": statistics.fmean(fitness),
                      "best_score": max(fitness),
                      "cooperation": coop_rate,
                      "reciprocators": recip_share})
        if verbose:
            bar = "#" * round(coop_rate * 30)
            print(f"{gen:>3}  {statistics.fmean(fitness):>9.2f}  {coop_rate:>10.0%}  "
                  f"{recip_share:>12.0%}   |{bar:<30}|")
        if gen == generations:
            break

        # Breed the next generation.
        parents = select_parents(population, fitness, rng, selection_strength)
        children = []
        for k in range(0, pop_size, 2):
            a, b = crossover(parents[k], parents[(k + 1) % pop_size], crossover_rate, rng)
            children += [mutate(a, mutation_rate, rng), mutate(b, mutation_rate, rng)]
        population = children[:pop_size]

    return stats, population, fitness


# ---------------------------------------------------------------------------
# 5. Reporting
# ---------------------------------------------------------------------------

OUTCOMES = ["Reciprocators took over",
            "Cooperate with each other, but not TIT FOR TAT-like",
            "Defection still common"]


def classify_run(stats, window=5):
    """Sort a run into one of three endings, using its last few generations."""
    tail = stats[-window:]
    cooperation = statistics.fmean(s["cooperation"] for s in tail)
    reciprocators = statistics.fmean(s["reciprocators"] for s in tail)
    if reciprocators >= 0.5:
        return OUTCOMES[0]
    if cooperation >= 0.7:
        return OUTCOMES[1]
    return OUTCOMES[2]


def respond_to_script(genome, opponent_moves):
    """The moves a strategy makes against an opponent playing a fixed script."""
    case = starting_case(genome)
    mine = []
    for theirs in opponent_moves:
        move = genome[case]
        mine.append(move)
        case = (case * 4 + OUTCOME[move + theirs]) % TABLE_SIZE
    return "".join(mine)


def describe(genome):
    """Print how a strategy behaves: short scripted games, then scores."""
    print(f"  Strategy string: {genome[:TABLE_SIZE]}  start: {genome[TABLE_SIZE:]}")
    print("  Short test games (opponent plays a fixed script):")
    scripts = [("opponent defects once", "CCCDCCCCCC"),
               ("opponent defects twice in a row", "CCCDDCCCCC"),
               ("opponent always defects", "DDDDDDDDDD")]
    for name, script in scripts:
        print(f"    {name + ':':<34} opponent {' '.join(script)}")
        print(f"    {'':<34} strategy {' '.join(respond_to_script(genome, script))}")
    print("  Average points per move against classic strategies:")
    for name, other in [("ALWAYS COOPERATE", ALWAYS_COOPERATE),
                        ("ALWAYS DEFECT", ALWAYS_DEFECT),
                        ("TIT FOR TAT", TIT_FOR_TAT),
                        ("itself", genome)]:
        mine, theirs, _ = play(genome, other)
        print(f"    vs {name:<17} {mine / ROUNDS:.2f}  (opponent gets {theirs / ROUNDS:.2f})")
    print(f"  Counts as a reciprocator: {'yes' if is_reciprocator(genome) else 'no'}")


def plot(all_stats, path, title_note=""):
    """Small multiples, each with its own single y-axis.

    Panels 1-2: cooperation and average score by generation (faint lines are
    individual runs, the bold line is their mean). Panel 3: how the runs
    ended, or -- for a single run -- the share of reciprocators over time.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter

    surface, ink, ink2, muted = "#fcfcfb", "#0b0b0b", "#52514e", "#898781"
    grid, axis_c, series = "#e1e0d9", "#c3c2b7", "#2a78d6"
    plt.rcParams["font.family"] = "DejaVu Sans"

    runs = len(all_stats)
    gens = [s["generation"] for s in all_stats[0]]
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8), facecolor=surface,
                             gridspec_kw={"width_ratios": [1, 1, 1.1]})

    def style(ax, title):
        ax.set_facecolor(surface)
        ax.set_title(title, loc="left", color=ink, fontsize=11.5, pad=10)
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        ax.spines["bottom"].set_color(axis_c)
        ax.tick_params(colors=muted, labelsize=9, length=0)

    def line_panel(ax, key, title, ylim, pct):
        style(ax, title)
        if runs > 1:
            for stats in all_stats:
                ax.plot(gens, [s[key] for s in stats], color=series, alpha=0.13, lw=1)
        mean = [statistics.fmean(st[g][key] for st in all_stats) for g in range(len(gens))]
        ax.plot(gens, mean, color=series, lw=2, solid_capstyle="round", solid_joinstyle="round")
        ax.plot(gens[-1], mean[-1], "o", ms=8, color=series, mec=surface, mew=2, zorder=5)
        ax.annotate(f"{mean[-1]:.0%}" if pct else f"{mean[-1]:.2f}", (gens[-1], mean[-1]),
                    xytext=(7, 0), textcoords="offset points", va="center", color=ink, fontsize=10)
        ax.set_ylim(*ylim)
        ax.set_xlim(0, gens[-1] + 5)
        if pct:
            ax.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
        ax.set_xlabel("Generation", color=ink2, fontsize=10)
        ax.grid(axis="y", color=grid, lw=1)
        ax.set_axisbelow(True)

    line_panel(axes[0], "cooperation", "Share of moves that are cooperative", (0, 1.02), True)
    line_panel(axes[1], "avg_score", "Average points per move", (0, 5), False)
    # A population's average can never fall below 1 (mutual defection), so
    # the space under that line is always empty -- a safe place for its label.
    for y, txt, dy, va in [(3, "everyone cooperates = 3", 0.1, "bottom"),
                           (1, "everyone defects = 1", -0.1, "top")]:
        axes[1].axhline(y, color=axis_c, lw=1, zorder=0)
        axes[1].text(1, y + dy, txt, color=muted, fontsize=9, va=va)

    ax = axes[2]
    if runs > 1:
        style(ax, f"How the {runs} runs ended")
        counts = [sum(classify_run(st) == o for st in all_stats) for o in OUTCOMES]
        ypos = list(range(len(OUTCOMES)))[::-1]
        ax.barh(ypos, counts, height=0.32, color=series)
        for y, c, label in zip(ypos, counts, OUTCOMES):
            ax.text(0, y + 0.3, label, color=ink2, fontsize=10, va="bottom")
            ax.text(c + runs * 0.015, y, f"{c} of {runs}", color=ink, fontsize=10, va="center")
        ax.set_xlim(0, runs * 1.12)
        ax.set_ylim(-0.5, len(OUTCOMES) - 0.2)
        ax.set_yticks([])
        ax.set_xlabel("Number of runs", color=ink2, fontsize=10)
    else:
        line_panel(ax, "reciprocators", "Share of strategies that are reciprocators", (0, 1.02), True)

    what = f"{runs} runs" if runs > 1 else "one run"
    fig.suptitle(f"GA strategies playing the Prisoner's Dilemma against each other "
                 f"({what}, population 20{title_note})",
                 x=0.012, ha="left", color=ink, fontsize=13.5, fontweight="bold")
    sub = ("Faint lines: individual runs.  Bold line: average across runs.  "
           "Endings judged on each run's last 5 generations."
           if runs > 1 else "Reciprocator: cooperates with TIT FOR TAT and can't be exploited "
                            "by ALWAYS DEFECT.")
    fig.text(0.012, 0.9, sub, color=ink2, fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.89), w_pad=3)
    fig.savefig(path, dpi=150, facecolor=surface)
    print(f"\nChart saved to {path}")


def fixed_experiment(args, settings):
    """Experiment 1: evolve against eight fixed opponents, then test the
    winners somewhere new to see whether they are generalists or specialists."""
    tft_score = score_against_fixed(TIT_FOR_TAT)
    print("Experiment 1: evolving against 8 fixed opponents")
    print(f"TIT FOR TAT's score against them: {tft_score:.2f} points per move\n")

    first_seed = 1 if args.seed is None else args.seed
    winners = []                                  # (score, strategy, seed)
    for r in range(args.runs):
        seed = first_seed + r
        stats, population, fitness = run(seed=seed, verbose=args.runs == 1,
                                         opponents="fixed", **settings)
        i = max(range(len(population)), key=fitness.__getitem__)
        winners.append((fitness[i], population[i], seed))
        if args.runs > 1:
            mark = "beats" if fitness[i] > tft_score else "does not beat"
            print(f"run {r + 1:>2} (seed {seed:>2}): best strategy scores {fitness[i]:.2f} "
                  f"-> {mark} TIT FOR TAT")

    beat = sum(score > tft_score for score, _, _ in winners)
    print(f"\nThe GA's best strategy beat TIT FOR TAT in {beat} of {args.runs} run(s) "
          f"(average best {statistics.fmean(w[0] for w in winners):.2f} vs {tft_score:.2f}).")

    best_score, best, best_seed = max(winners)
    print(f"\nHow the top strategy (seed {best_seed}) did it -- points per move:")
    print(f"  {'opponent':<24} {'evolved':>7}  {'TIT FOR TAT':>11}")
    for name, opp in FIXED_OPPONENTS.items():
        print(f"  {name:<24} {play(best, opp)[0] / ROUNDS:>7.2f}  "
              f"{play(TIT_FOR_TAT, opp)[0] / ROUNDS:>11.2f}")

    # A new environment: strategies that evolved by playing each other
    # (the final populations of 10 runs of experiment 2).
    print("\nNow move the winners to a new environment: 200 strategies that evolved "
          "by playing each other (experiment 2, seeds 1-10)...")
    pool = []
    for seed in range(1, 11):
        _, population, _ = run(seed=seed, verbose=False, **settings)
        pool += population
    new_score = lambda g: sum(play(g, o)[0] for o in pool) / (len(pool) * ROUNDS)
    tft_new = new_score(TIT_FOR_TAT)
    winners_new = [new_score(g) for _, g, _ in winners]
    beat_new = sum(x > tft_new for x in winners_new)
    print(f"  TIT FOR TAT scores {tft_new:.2f}; the evolved winners average "
          f"{statistics.fmean(winners_new):.2f} and beat it in {beat_new} of {len(winners)}.")
    print("  Lesson: the GA tailored its strategies to the opponents it was tested on.")


# ---------------------------------------------------------------------------
# 6. Command line
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--generations", type=int, default=50)
    parser.add_argument("--pop-size", type=int, default=20)
    parser.add_argument("--crossover-rate", type=float, default=0.7,
                        help="chance a pair of parents is crossed over (0 = mutation only)")
    parser.add_argument("--mutation-rate", type=float, default=0.5 / GENOME_LENGTH,
                        help="chance each letter flips (default: about half a flip per strategy)")
    parser.add_argument("--selection-strength", type=float, default=1.0,
                        help="1 = Axelrod-style (1 s.d. above average -> 2 offspring); "
                             "0.5 = Mitchell's gentler sigma scaling")
    parser.add_argument("--seed", type=int, default=None,
                        help="random seed (default: 16 for one run, seeds 1, 2, 3... for several)")
    parser.add_argument("--runs", type=int, default=1, help="number of independent runs")
    parser.add_argument("--opponents", choices=["each-other", "fixed"], default="each-other",
                        help="each-other = strategies play each other (experiment 2, default); "
                             "fixed = strategies play 8 fixed opponents (experiment 1)")
    parser.add_argument("--plot", metavar="FILE.png",
                        help="save a chart of the run(s) (each-other mode only)")
    args = parser.parse_args()

    check_encoding()
    settings = dict(generations=args.generations, pop_size=args.pop_size,
                    crossover_rate=args.crossover_rate, mutation_rate=args.mutation_rate,
                    selection_strength=args.selection_strength)

    if args.opponents == "fixed":
        fixed_experiment(args, settings)
        return

    if args.runs == 1:
        # Seed 16 is a run where the book's story plays out clearly:
        # defection takes over, then reciprocators rescue cooperation.
        seed = 16 if args.seed is None else args.seed
        print(f"Seed {seed}\n")
        stats, population, fitness = run(seed=seed, verbose=True, **settings)
        all_stats = [stats]
        best = population[max(range(len(population)), key=fitness.__getitem__)]
        print(f"\nEnding: {classify_run(stats)}")
        print("\nBest strategy in the final generation:")
        describe(best)
    else:
        first_seed = 1 if args.seed is None else args.seed
        all_stats = []
        print(f"{'run':>3}  {'seed':>4}  {'start coop':>10}  {'lowest coop (gen)':>17}  "
              f"{'end coop*':>9}  {'end score*':>10}   ending*")
        for r in range(args.runs):
            seed = first_seed + r
            stats, _, _ = run(seed=seed, verbose=False, **settings)
            all_stats.append(stats)
            low = min(stats, key=lambda s: s["cooperation"])
            end = stats[-5:]
            print(f"{r + 1:>3}  {seed:>4}  {stats[0]['cooperation']:>10.0%}  "
                  f"{low['cooperation']:>10.0%} ({low['generation']:>2})  "
                  f"{statistics.fmean(e['cooperation'] for e in end):>9.0%}  "
                  f"{statistics.fmean(e['avg_score'] for e in end):>10.2f}   "
                  f"{classify_run(stats)}")
        print("  * averaged over each run's last 5 generations")
        print("\nAverage across runs:")
        print(f"{'gen':>3}  {'avg score':>9}  {'cooperation':>11}  {'reciprocators':>13}")
        for g in range(0, args.generations + 1, 5):
            avg = lambda key: statistics.fmean(s[g][key] for s in all_stats)
            print(f"{g:>3}  {avg('avg_score'):>9.2f}  {avg('cooperation'):>10.0%}  "
                  f"{avg('reciprocators'):>12.0%}")
        print("\nEndings:")
        for o in OUTCOMES:
            print(f"  {sum(classify_run(st) == o for st in all_stats):>3}  {o}")

    if args.plot:
        note = ", no crossover" if args.crossover_rate == 0 else ""
        plot(all_stats, args.plot, note)


if __name__ == "__main__":
    main()