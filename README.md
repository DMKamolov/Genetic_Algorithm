# Evolving Cooperation

**How a genetic algorithm learns to play the Prisoner's Dilemma.** DCS 340 · Evolutionary Algorithms · Project II, Bates College, fall 2026.

[![Evolving Cooperation: title slide](slides/cover.png)](slides/GA_Prisoners_Dilemma.pdf)

In this project I re-create Robert Axelrod's 1987 experiment, following Melanie Mitchell's account of it in Chapter 1 of *An Introduction to Genetic Algorithms*. A genetic algorithm (GA) evolves strategies for the repeated Prisoner's Dilemma, first against a fixed set of opponents and then against each other. Everything runs from one Python file, [`axelrod_ga.py`](axelrod_ga.py).

- **Slides** from my class presentation on 10/29: [slides/GA_Prisoners_Dilemma.pdf](slides/GA_Prisoners_Dilemma.pdf)
- **Portfolio:** this project on my site, [diyor.me/work](https://diyor.me/work/)

## Contents

1. [Why I chose this topic](#why-i-chose-this-topic)
2. [What is a genetic algorithm?](#what-is-a-genetic-algorithm)
3. [The Prisoner's Dilemma](#the-prisoners-dilemma)
4. [Axelrod's tournaments](#axelrods-tournaments-the-simplest-won)
5. [A strategy as a 70-letter chromosome](#a-strategy-as-a-70-letter-chromosome)
6. [Two ways to measure fitness](#two-ways-to-measure-fitness)
7. [Experiment 1: specialists win at home](#experiment-1-specialists-win-at-home)
8. [Experiment 2: collapse, then cooperation](#experiment-2-collapse-then-cooperation)
9. [40 runs, three different endings](#40-runs-three-different-endings)
10. [Why it works: building blocks](#why-it-works-building-blocks)
11. [Why a GA here, and when not](#why-a-ga-here-and-when-not)
12. [What I learned](#what-i-learned)
13. [The class activity](#the-class-activity)
14. [Try it yourself](#try-it-yourself)
15. [How I used generative AI](#how-i-used-generative-ai)
16. [References](#references)

## Why I chose this topic

I started with three basic questions:

1. What is a genetic algorithm?
2. What can you actually do with one?
3. Why would you use a GA instead of another algorithm?

This project is me answering them.

The Prisoner's Dilemma was a good place to do that, for two reasons. First, it is groundwork for Project III and for my thesis: I see the GA as a possible model for the next project. Second, it is a lens on policy in Central Asia. Can a GA show how governments and public agencies in the region make decisions across different situations? When does cooperation pay, and how does the answer shift over time, across regions, and as the environment changes?

The game is also easy to understand, so the attention stays on the algorithm. And every part of a GA shows up in a form you can actually read. The best strategy depends on what everyone else does, which is true of markets, politics and evolution alike.

## What is a genetic algorithm?

John Holland developed the GA in the 1960s and 70s, inspired by natural selection. The whole algorithm is five steps, repeated:

| Step | What happens | In this project |
|---|---|---|
| 1. Population | Start with random candidates | 20 random strategy strings |
| 2. Fitness | Score each one with a fitness function | Average points per move when it plays the game |
| 3. Selection | Better scorers get more children | Fitness-proportionate, scaled by the spread of fitness |
| 4. Crossover | A child takes the start of one parent's string and the rest from the other | Single-point crossover on 70% of pairs |
| 5. Mutation | A few letters flip at random (C to D), so the population never loses options | About half a letter per strategy per generation |

Then repeat, here for 50 generations, ideally until the GA stops making progress.

> "Genetic algorithms are naive attempts to mimic naive evolution." — Patrick H. Winston, MIT ([lecture](https://learn.mit.edu/video/10806/lecture-13-learning-genetic-algorithms?playlist=10792))

The key idea is that the algorithm never knows what a good strategy looks like. It only needs a way to score one. That is what makes GAs useful when you can judge a solution but don't know how to build one.

## The Prisoner's Dilemma

Two players each choose, without talking to each other, to **cooperate (C)** or **defect (D)**. Points in each cell are (you, them):

|  | They cooperate | They defect |
|---|---|---|
| **You cooperate** | 3, 3 (both rewarded) | 0, 5 (you're the sucker) |
| **You defect** | 5, 0 (you exploit them) | 1, 1 (both punished) |

Points stand in for prison time (points = 5 − years in prison), so more points means less time.

1. **Defecting always pays more for you.** If they cooperate, 5 beats 3. If they defect, 1 beats 0.
2. **But two defectors both lose.** They get 1 point each instead of 3 each. That is the dilemma. In economic terms, mutual defection is the Nash equilibrium.
3. **Repeat the game and things change.** Today's move can be rewarded or punished tomorrow. Can cooperation emerge among selfish players?

Real-world versions include arms races, price wars between firms, trade disputes and climate agreements.

## Axelrod's tournaments: the simplest won

In the early 1980s the political scientist Robert Axelrod ran two computer tournaments. Researchers from many fields sent in programs that played the repeated game against each other in a round robin. The first tournament had 14 entries and the second had 63. Some were sophisticated, using Markov models and Bayesian inference to predict opponents.

Both times the winner was the simplest entry: **TIT FOR TAT**, by Anatol Rapoport. It cooperates first, then copies whatever the opponent did last.

```
Opponent     C C D C C D D C
TIT FOR TAT  C C C D C C D D
```

Each of its moves echoes the opponent's previous one. It works because it is:

- **Nice:** it never defects first.
- **Retaliatory:** it punishes a defection at once, so it can't be exploited.
- **Forgiving:** it cooperates again as soon as the other player does.

Axelrod then asked whether a genetic algorithm could discover strategies like this on its own.

## A strategy as a 70-letter chromosome

This is the clever part, and I think the most important lesson: how do you turn a strategy into a string a GA can work on?

Axelrod's trick is to treat a strategy as a lookup table.

1. A strategy remembers the last 3 games.
2. Each game has 4 possible outcomes: CC, CD, DC, DD.
3. So there are 4 × 4 × 4 = **64** possible histories, and the strategy has one letter (C or D) for each.
4. Add **6** letters for an imaginary history before the first game, so the strategy knows what to do on move one. That makes **70** letters.

Here is TIT FOR TAT as a lookup table. It copies the opponent's last move, so it reads C, D, C, D… all the way down:

| # | Last 3 games | Next move |
|---|---|---|
| 1 | CC CC CC | C |
| 2 | CC CC CD | D |
| 3 | CC CC DC | C |
| 4 | CC CC DD | D |
| … | … | … |
| 64 | DD DD DD | D |

Read the moves from top to bottom and you have the chromosome: `CDCD…D`, followed by the 6 starting letters.

In the code, a history becomes a case number from 0 to 63 by reading the three outcomes as base-4 digits, oldest first (CC = 0, CD = 1, DC = 2, DD = 3). For example, `CC CC CD` is 0·16 + 0·4 + 1 = **1**, which is the book's case 2. After each game the newest outcome is shifted in and the oldest drops out: `case = (case * 4 + newest_outcome) % 64`. TIT FOR TAT defects exactly when the case number is odd, because the opponent defected last time in CD (1) and DD (3). `check_encoding()` tests this against the scores the book gives.

There are 2⁷⁰ ≈ 1.2 × 10²¹ possible strategies, far too many to try one by one. Each GA run tests only 20 × 50 = 1,000 of them, and still finds good ones. That is exactly the kind of problem GAs are built for.

GA vocabulary: the 70-letter string is the **chromosome**, each position is a **locus**, and C or D is the **allele**.

## Two ways to measure fitness

The fitness function is where the two experiments differ, and it turns out to change everything.

| | Experiment 1: fixed opponents | Experiment 2: each other |
|---|---|---|
| Who each strategy plays | The same 8 classic strategies (ALWAYS DEFECT, GRUDGER, PAVLOV…) | The other 19 strategies and itself |
| The test | Never changes: a static fitness landscape | Changes as the population evolves: a moving landscape |
| What it is | An ordinary optimization problem | A model of coevolution |

Both experiments use a population of 20, 50 generations and 151 moves per game. Selection is scaled by the spread of fitness, crossover is single-point on 70% of pairs, and about half a letter is flipped per strategy per generation.

Axelrod's original 8 opponents aren't listed in Mitchell's book, so I used 8 well-known strategies instead: ALWAYS COOPERATE, ALWAYS DEFECT, ALTERNATOR, TIT FOR TWO TATS, SUSPICIOUS TIT FOR TAT, GRUDGER, PAVLOV and HARD TIT FOR TAT.

## Experiment 1: specialists win at home

```
python axelrod_ga.py --opponents fixed --runs 40
```

**In 38 of 40 runs** the GA's best strategy beat TIT FOR TAT against the eight fixed opponents, with 2.72 versus 2.62 points per move. That matches what Axelrod reported.

Points per move for the best strategy (seed 4) against each opponent:

| Opponent | TIT FOR TAT | GA's best strategy |
|---|---|---|
| Always cooperate | 3.00 | 3.00 |
| Always defect | 0.99 | 0.99 |
| Alternator | 2.50 | **2.99** |
| Tit for two tats | 3.00 | 3.00 |
| Suspicious tit for tat | 2.48 | **2.97** |
| Grudger | 3.00 | 3.00 |
| Pavlov | 3.00 | 3.00 |
| Hard tit for tat | 3.00 | 3.00 |

It ties with TIT FOR TAT almost everywhere, but it learned two tricks. It always defects against ALTERNATOR, which just flips between C and D. And it avoids an endless cycle of revenge with SUSPICIOUS TIT FOR TAT, which opens with a defection.

Then I moved these winners to a new environment: strategies that evolved in experiment 2. There they beat TIT FOR TAT **in only 3 of 40 runs**, with 1.96 versus 2.15. So the GA didn't find a better strategy in general. It found specialists tuned to exploit the exact opponents it was tested on. Axelrod's conclusion was the same: the GA builds specialists, just as evolution does.

## Experiment 2: collapse, then cooperation

```
python axelrod_ga.py
```

Here the strategies play each other. This is one run (seed 16), and it shows exactly what Mitchell's book describes:

| Generation | What happens |
|---|---|
| 0 | Random strategies: 49% of moves are cooperative |
| 6 | 0% cooperation: defectors have exploited everyone |
| 6–30 | A world of defectors, scoring about 1 point per move |
| 30–32 | Reciprocators (TIT FOR TAT-like strategies) appear and spread to 85% of the population; cooperation jumps to 82% |
| 50 | 96% cooperation, 2.94 points per move |

Cooperators collapse first because defectors exploit them, so defectors have more offspring. Around generation 30, mutation and crossover produce **reciprocators**: strategies that cooperate with cooperators and punish defectors. When two of them meet they get 3 points per move each, and defectors can't exploit them, so they spread fast. Nobody designed this. Cooperation emerged from selection alone.

In the code, `is_reciprocator()` counts a strategy as a reciprocator if it scores at least 2.5 points per move with TIT FOR TAT and at least 0.9 against ALWAYS DEFECT, meaning it is suckered on no more than about 1 move in 10.

## 40 runs, three different endings

```
python axelrod_ga.py --runs 40 --plot runs.png
python axelrod_ga.py --runs 40 --crossover-rate 0
```

I ran experiment 2 forty times with different random seeds:

![40 runs of experiment 2: share of cooperative moves, average points per move, and how the runs ended](results/runs.png)

| How the run ended | With crossover | Without crossover |
|---|---|---|
| Reciprocators took over | 6 | 1 |
| Cooperate only with each other | 19 | 21 |
| Defection still common | 15 | 18 |

- **25 of 40 runs ended mostly cooperative**, but only 6 ended with true TIT FOR TAT-like reciprocators.
- **The other 19 formed clubs:** strategies that cooperate with each other but would be exploited by outsiders, or would exploit them. With no such outsiders left in the population, nothing pushed them to improve.
- **Reciprocators won 6 times with crossover and only once without it.** Mitchell suggests this follow-up. It hints that crossover assembles good building blocks, though with 40 runs it is a hint, not proof.

Across the 40 runs, cooperation rose from 51% at generation 0 to 72% at generation 50, and the average score from 2.25 to 2.50. What I learned is that we need to run GAs as many times as possible for a better result. 

## Why it works: building blocks

Holland's answer to why a GA works at all is building blocks.

A **schema** is a template with wildcards (`*`). This one fixes only the first two letters:

```
C D * * * * * * * * …
```

In plain words: cooperate after peace (`CC CC CC`), but hit back after a surprise defection (`CC CC CD`). The other 68 letters can be anything. That is the core of TIT FOR TAT. It has two fixed letters (**order 2**), sitting side by side (**defining length 1**).

The **Schema Theorem** (Holland, 1975): the number of copies of a pattern next generation is at least the number now, times its relative fitness, times the chance it survives crossover, times the chance it survives mutation.

E[m(H, t+1)] ≥ m(H, t) · (û / f̄) · (1 − p<sub>c</sub> · d(H) / (l − 1)) · (1 − p<sub>m</sub>)<sup>o(H)</sup>

Three consequences:

1. **Selection grows good schemas.** Above-average patterns get more copies every generation.
2. **Short patterns survive.** Crossover rarely cuts a compact pattern, and mutation rarely hits one with few fixed letters.
3. **Crossover assembles them.** Good blocks from different parents combine (the Building Block Hypothesis). Our crossover-off runs fit this.

Caveat: the theory is debated (Mitchell, Ch. 4). Fitness estimates are noisy, and it says little about how new blocks appear, so I treat it as intuition rather than proof.

## Why a GA here, and when not

**A good fit here:**

- **Huge search space.** There are 2⁷⁰ strategies, with no way to try them all.
- **No formula, no gradient.** A strategy can only be scored by letting it play.
- **Scoring is cheap.** A 151-move game takes microseconds.
- **A population is natural here.** In experiment 2, the strategies are each other's environment.

**Watch out:**

- **No free lunch.** No algorithm is best on every problem (Wolpert & Macready). A GA only wins when its assumptions match the problem.
- **Many evaluations.** About 10,700 games per run of experiment 2.
- **Results vary.** Same settings, different seeds, different endings.
- **Many knobs to tune.** Population size, rates and the encoding all change the outcome, and the GA optimizes exactly what you measure, even if that isn't what you meant.

A fair evaluation would compare it against random search, hill climbing, simulated annealing and reinforcement learning. That would be a good extension project.

## What I learned


1. **You get what you measure.** Against fixed opponents, the GA exploited every quirk of its test instead of finding a general strategy.
2. **Fixed versus moving targets changes everything.** Fixed opponents bred specialists; opponents that evolved too sometimes bred reciprocators.
3. **Randomness is part of the result.** 40 runs gave three different endings.

What i think a GA is that it is a search engine you steer through two choices, the encoding and the fitness function.

The second lesson is what led me to Project III: if a GA optimizes exactly what you measure, what happens when the measure itself points the wrong way? See [Searching without a goal](https://github.com/DMKamolov/novelty_search#readme).

## The class activity

I led a 20-minute activity after the presentation.

**1. Predict, then run (5 min).** Everyone votes on whether cooperation will win by generation 50, then we run:

```
python axelrod_ga.py --seed 34
```

In this run, cooperation forms by generation 20 (97% of moves) with no reciprocators at all. Defectors then invade it around generations 34–37, and cooperation falls to 0%. Reciprocators win it back from generation 40, reaching 90% of the population by generation 42. Question: why could defectors invade a cooperative population? (Those cooperators were exploitable.)

**2. Change one thing (10 min, in groups).**

| Group | Change | What to look for |
|---|---|---|
| A | Change the two 5s in `PAYOFF` to 8 | Does defection dominate? |
| B | Add `--crossover-rate 0 --runs 40` | Fewer reciprocator endings? |
| C | Set `MEMORY = 1` | Strategies remember one game, so 6 letters instead of 70 |
| D | Add `--opponents fixed --runs 40` | How do the winners do in a new environment? |

Each group reports what changed and why they think so.

**3. Debate (5 min).**

- What is the "best" strategy if it depends on everyone else?
- With temptation 8, is it still a Prisoner's Dilemma? (A repeated Prisoner's Dilemma needs 2 × 3 > temptation + 0. With 8, two players do better by taking turns exploiting each other than by cooperating.)
- When would you not use a GA here?
- Where do you see this in real life?

## Try it yourself

You need Python 3. The script uses only the standard library; matplotlib is needed only for `--plot`.

```
python axelrod_ga.py                               # one run (seed 16), generation by generation
python axelrod_ga.py --seed 34                     # invasion and recovery
python axelrod_ga.py --runs 40 --plot runs.png     # 40 runs + chart
python axelrod_ga.py --opponents fixed --runs 40   # experiment 1
python axelrod_ga.py --crossover-rate 0 --runs 40  # no crossover
```

These five commands reproduce every result in this README. Other options: `--generations`, `--pop-size`, `--mutation-rate`, `--selection-strength` (0.5 is Mitchell's gentler scaling) and `--seed`. `python axelrod_ga.py --help` lists them all.

### Repository layout

```
axelrod_ga.py      the whole project, in six sections:
                     1. the game          2. reading a strategy string
                     3. hand-written strategies (TIT FOR TAT and the 8 fixed opponents)
                     4. the genetic algorithm
                     5. reporting (endings, strategy descriptions, the chart)
                     6. command line
runs.png           the 40-run chart for experiment 2
slides/            my class presentation (PDF) and its title slide
```

## How I used generative AI


- **Repository fixes:** Claude Code removed an unneeded top-level matplotlib import, completed a sentence in the code's docstring, and exported my slides to PDF.
- It helped me review my code, write it and compare if it does what I want it to do. 
- I also used it for extensive research of the topic.

## References

- Mitchell, M. (1996). *An Introduction to Genetic Algorithms*. MIT Press. Chapters 1 and 4.
- Axelrod, R. (1984). *The Evolution of Cooperation*. Basic Books.
- Axelrod, R. (1987). The evolution of strategies in the iterated Prisoner's Dilemma. In L. Davis (Ed.), *Genetic Algorithms and Simulated Annealing*.
- Holland, J. H. (1975). *Adaptation in Natural and Artificial Systems*. University of Michigan Press.
- Wolpert, D. H., & Macready, W. G. (1997). No free lunch theorems for optimization. *IEEE Transactions on Evolutionary Computation*, 1(1).
- Winston, P. H. [Lecture 13: Learning: Genetic Algorithms](https://learn.mit.edu/video/10806/lecture-13-learning-genetic-algorithms?playlist=10792). MIT 6.034.
- [What is a Genetic Algorithm?](https://www.cs.cmu.edu/Groups/AI/util/html/faqs/ai/genetic/part2/faq-doc-2.html) The comp.ai.genetic FAQ, Carnegie Mellon.
