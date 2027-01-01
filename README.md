# ATFPM

**Agentic Transfer Learning based Fuzzy Pattern Mining**

[![PyPI](https://img.shields.io/pypi/v/atfpm)](https://pypi.org/project/atfpm/)
[![release](https://github.com/veenaRage/atfpm/actions/workflows/publish.yml/badge.svg)](https://github.com/veenaRage/atfpm/actions/workflows/publish.yml)
[![Python 3.12+](https://img.shields.io/badge/python-3.12%2B-blue)](https://www.python.org/)
[![licence: AGPL-3.0](https://img.shields.io/badge/licence-AGPL--3.0-blue)](https://github.com/veenaRage/atfpm/blob/main/LICENSE)

ATFPM is a Python library that finds patterns in fuzzy data. In such data, an item belongs to a row only to a *degree* between 0 and 1: a
PM2.5 reading of 52 µg/m³ can be *Unhealthy for sensitive groups* to the degree 0.78 and *Unhealthy* to the degree 0.22. The name says what the library combines:

- **Fuzzy pattern mining.** One compiled, multithreaded search finds frequent, correlated, periodic, partially periodic,
  segment-periodic and georeferenced patterns, and a second one finds coverage patterns. The constraints of the first can be combined
  freely. Both replace the CPU programs for fuzzy data in [PAMI](https://github.com/UdayLab/PAMI).
- **Agentic.** Agents turn a request in words into a mining task, plan it, run it within limits of time and memory, check the result
  independently and explain it. A person approves the plan, and no language model is needed.
- **Transfer learning.** The agents reuse what earlier datasets have taught: the membership functions, the threshold that gives a wanted
  number of patterns, and the fastest execution settings.

[Website and notebooks](https://veenarage.github.io/atfpm/) · [Changelog](https://github.com/veenaRage/atfpm/blob/main/CHANGELOG.md) · [Contributing](https://github.com/veenaRage/atfpm/blob/main/CONTRIBUTING.md) ·
[Issues](https://github.com/veenaRage/atfpm/issues)

![The framework of ATFPM: input, ten steps of the agents, mining engine, local knowledge, optional server and output](https://veenarage.github.io/atfpm/multimedia/framework.jpg)

## Choose your guide

| You want to | Guide |
|---|---|
| use ATFPM on one computer, without a server | [Work alone](https://veenarage.github.io/atfpm/solo.html) |
| receive the models of other computers, and share yours or not | [Use a server](https://veenarage.github.io/atfpm/client.html), and [below](#sharing-what-was-learned) |
| collect the models of a group or of the public | [Run a server](https://veenarage.github.io/atfpm/server.html), and [below](#sharing-what-was-learned) |
| see how each algorithm works, in pictures and animations | [Algorithms](https://veenarage.github.io/atfpm/algorithms.html) |
| change ATFPM, or connect another program to it | [Develop](https://veenarage.github.io/atfpm/developer.html) |

## Installation

Python 3.12 or later is needed, and Linux for the agents.

| Command | Installs |
|---|---|
| `pip install atfpm` | the mining core |
| `pip install "atfpm[agent]"` | also the agents |
| `pip install "atfpm[all]"` | also data frames, figures and maps |
| `pip install "atfpm[server]"` | the agents and the transfer-learning server |

The first call after an installation compiles the search, which takes about ten seconds; the compiled code is then kept.

## Quick start

```python
import atfpm

database = atfpm.FuzzyDatabase.fromRows(                             # or FuzzyDatabase.fromFile("database.txt")
    [["PM2.5.High", "NO2.High"], ["PM2.5.High", "NO2.Low"], ["PM2.5.High", "NO2.High"]],
    [[0.8, 0.6], [0.5, 1.0], [0.9, 0.7]],
    stamps=[1, 2, 4])

for parameter in atfpm.parameters(database):                         # what this database needs and allows
    print(parameter.name, parameter.status, parameter.reason)

patterns = atfpm.mine(database, minSup=1, maxPer=3)
for labels, measures in patterns.top(3):
    print(labels, measures)
```

The last loop prints:

```
('PM2.5.High',) {'support': 2.2, 'periodicity': 2}
('NO2.High',) {'support': 1.3, 'periodicity': 3}
('NO2.High', 'PM2.5.High') {'support': 1.3, 'periodicity': 3}
```

The degree of a pattern in a row is the smallest degree of its labels there, and its **support** is the sum of these degrees over all
rows. `{NO2.High, PM2.5.High}` occurs in the first and the last row, so its support is 0.6 + 0.7 = 1.3. Its **periodicity**, the longest
time without it, is 3. An int `minSup` is an absolute support, and a float is a proportion of the rows.

If you know how many patterns you want, but no threshold, ask for the strongest ones. A large result can be condensed:

```python
best = atfpm.mineTopK(database, k=20, minLength=2, maxPer=3)         # exact, ties included
patterns.closed(), patterns.maximal()                                # without the patterns that others imply
patterns.rules(minConf=0.6, minLift=1.2)                             # fuzzy association rules
```

In a terminal, the first command describes a database and its parameters, and the second mines it:

```
python -m atfpm database.txt
python -m atfpm database.txt --minSup 0.1 --maxPer 24
```

## Which patterns do you need?

Every family has a function in `atfpm.patterns` and an executed notebook, with a small example that can be checked by hand, real data and a
parameter study.

| Question | Algorithm | Notebook |
|---|---|---|
| Which items occur together often? | [`frequent`](https://github.com/veenaRage/atfpm/blob/main/atfpm/patterns/frequent.py) | [02](https://veenarage.github.io/atfpm/notebooks/02_frequent_patterns.html) |
| Which items belong together, also if they are rare? | [`correlated`](https://github.com/veenaRage/atfpm/blob/main/atfpm/patterns/correlated.py) | [03](https://veenarage.github.io/atfpm/notebooks/03_correlated_patterns.html) |
| Which items occur together regularly? | [`periodic`](https://github.com/veenaRage/atfpm/blob/main/atfpm/patterns/periodic.py) | [04](https://veenarage.github.io/atfpm/notebooks/04_periodic_patterns.html) |
| Which are regular for some time, even if absent for long at others? | [`partiallyPeriodic`](https://github.com/veenaRage/atfpm/blob/main/atfpm/patterns/partiallyPeriodic.py) | [05](https://veenarage.github.io/atfpm/notebooks/05_partially_periodic_patterns.html) |
| Which events happen at the same time of the day, day after day? | [`segmentPeriodic`](https://github.com/veenaRage/atfpm/blob/main/atfpm/patterns/segmentPeriodic.py) | [06](https://veenarage.github.io/atfpm/notebooks/06_segment_periodic_patterns.html) |
| Which nearby places behave alike at the same time? | [`georeferenced`](https://github.com/veenaRage/atfpm/blob/main/atfpm/patterns/georeferenced.py) | [07](https://veenarage.github.io/atfpm/notebooks/07_georeferenced_patterns.html) |
| Which nearby places behave alike regularly? | [`georeferencedPeriodic`](https://github.com/veenaRage/atfpm/blob/main/atfpm/patterns/georeferencedPeriodic.py) | [08](https://veenarage.github.io/atfpm/notebooks/08_georeferenced_periodic_patterns.html) |
| Which few items reach many rows without repeating each other? | [`coverage`](https://github.com/veenaRage/atfpm/blob/main/atfpm/patterns/coverage.py) | [09](https://veenarage.github.io/atfpm/notebooks/09_coverage_patterns.html) |

Each algorithm has a file in [`atfpm/patterns`](https://github.com/veenaRage/atfpm/tree/main/atfpm/patterns) with its definition, its
pruning rules and an example. The compiled searches behind them are in
[`atfpm/engine/kernels.py`](https://github.com/veenaRage/atfpm/blob/main/atfpm/engine/kernels.py): `searchRoots` for all patterns that are
based on co-occurrence, and `coverRoots` for coverage patterns.

<details><summary>Pictures of all algorithms</summary>

**Frequent patterns.** Which items occur together often? ([animation](https://veenarage.github.io/atfpm/multimedia/frequent.gif))

![Frequent patterns: Three stations over eight hours. The degree of {A, B} is the smaller of its two degrees, and the sum 3.7 reaches minSup = 3.](https://veenarage.github.io/atfpm/multimedia/frequent.jpg)

**Correlated patterns.** Which items belong together, also if they are rare? ([animation](https://veenarage.github.io/atfpm/multimedia/correlated.gif))

![Correlated patterns: {A, B} has the all-confidence 3.7 / 5 = 0.74 and is kept; {A, C} has 0.14 and is dropped.](https://veenarage.github.io/atfpm/multimedia/correlated.jpg)

**Periodic patterns.** Which items occur together regularly? ([animation](https://veenarage.github.io/atfpm/multimedia/periodic.gif))

![Periodic patterns: The gaps between the hours of {A, B} are 1, 2, 1 and 3; the longest, 3, is within maxPer = 3.](https://veenarage.github.io/atfpm/multimedia/periodic.jpg)

**Partially periodic patterns.** Which are regular for some time, even if absent for long at others? ([animation](https://veenarage.github.io/atfpm/multimedia/partiallyPeriodic.gif))

![Partially periodic patterns: Three of the four gaps of {A, B} are at most maxIAT = 2, which reaches minPS = 3; the longer one is tolerated.](https://veenarage.github.io/atfpm/multimedia/partiallyPeriodic.jpg)

**Segment-periodic patterns.** Which events happen at the same time of the day, day after day? ([animation](https://veenarage.github.io/atfpm/multimedia/segmentPeriodic.gif))

![Segment-periodic patterns: Station A is unhealthy in the first and the fourth hour of both segments, with the support 1.5.](https://veenarage.github.io/atfpm/multimedia/segmentPeriodic.jpg)

**Georeferenced patterns.** Which nearby places behave alike at the same time? ([animation](https://veenarage.github.io/atfpm/multimedia/georeferenced.gif))

![Georeferenced patterns: A and B are neighbours and form a pattern; C is too far away and is never combined with them.](https://veenarage.github.io/atfpm/multimedia/georeferenced.jpg)

**Georeferenced periodic patterns.** Which nearby places behave alike regularly? ([animation](https://veenarage.github.io/atfpm/multimedia/georeferencedPeriodic.gif))

![Georeferenced periodic patterns: The neighbours A and B have the support 3.7, and their longest gap is 3 hours.](https://veenarage.github.io/atfpm/multimedia/georeferencedPeriodic.jpg)

**Coverage patterns.** Which few items reach many rows without repeating each other? ([animation](https://veenarage.github.io/atfpm/multimedia/coverage.gif))

![Coverage patterns: A and C together cover 6.5 of 8 hours, and C repeats only 23% of its support in the hours of A.](https://veenarage.github.io/atfpm/multimedia/coverage.jpg)

</details>

Four more notebooks explain [membership functions](https://veenarage.github.io/atfpm/notebooks/01_membership_functions.html),
[shorter results](https://veenarage.github.io/atfpm/notebooks/10_fewer_and_better_patterns.html) (top-k, closed, maximal, rules),
[synthetic databases](https://veenarage.github.io/atfpm/notebooks/12_synthetic_databases.html) and
[the agents](https://veenarage.github.io/atfpm/notebooks/11_agents_and_transfer_learning.html). To run them yourself:

```
git clone https://github.com/veenaRage/atfpm.git
cd atfpm
pip install -e ".[notebooks]"
jupyter lab notebooks
```

The data come from the [dataset page](https://u-aizu.ac.jp/~udayrage/download.html). `atfpm.data.datasets.load("pollution", rows=2160)`
downloads only as much of a file as it needs and keeps it in `~/.cache/atfpm/datasets`. Set `ATFPM_HOME` to use another folder than
`~/.cache/atfpm`, where the agents also keep their experiments and experience.

## Input files

A database is a text file with one row per line: the labels, a colon, and the degree of every label in the same order.
Labels and degrees are separated by tabs (or by another `sep`). A label is `item.term`, and a degree lies between 0 and 1.
The kind of database is recognised from the first row.

| Kind | A row is | Example (gaps are tabs) |
|---|---|---|
| transactional | a transaction | `a.Low  b.High:0.8  0.3` |
| temporal | a transaction that starts with its timestamp, an int | `5  a.Low  b.High:0.8  0.3` |
| segmented | a segment, such as a day, that starts with the position of every label | `1  2:a.Low  b.High:0.8  0.3` |

A file of neighbours holds an item and then its neighbours on every line, separated by tabs. For a table of numbers, use
`fuzzifyTable`, and for a file of quantities `fuzzifyFile`; see the notebook on [membership functions](https://veenarage.github.io/atfpm/notebooks/01_membership_functions.html).

## Parameters

| Parameter | Status | Depends on |
|---|---|---|
| `minSup` | **compulsory** for every co-occurrence search | nothing |
| `minRF`, `minCS`, `maxOR` | **compulsory** for coverage | nothing |
| a `Partition` | **compulsory** if the data are quantities | the data hold no degrees yet |
| `maxPer` | optional | timestamps |
| `maxIAT` with `minPS` | optional, given together | distinct timestamps |
| `neighbours` | optional | items with a location; `Neighbours.fromCoordinates(items, km)` computes them |
| `minAllConf`, `termsPerItem`, `maxLength` | optional | several items, or several terms per item |

Always active, without a parameter: at most one term of an item per pattern, exact sums, all pruning techniques. Chosen
from the data: the kind of database, the way in which two lists are joined, and the number of threads.

## Energy

Every result tells the energy of its search, whichever algorithm you use:

```python
found = patterns.periodic(database, 0.1, 24)
found.energy.joules            # of this run, or None if it is unknown
found.energy.source            # "measured", "estimated" or None
found.energy.processorJoules   # of the whole processors meanwhile, other programs included
```

**Measured.** ATFPM reads the counters of the processors (RAPL: Linux, Intel and AMD). They count everything that runs on the
computer, so that a run gets the part that equals its part of the CPU time of all programs. Memory and graphics cards are not
included. Below about 0.1 s the value is inaccurate. On most computers only the administrator may read the counters. This lets the
members of a group read them, also after a restart; replace `GROUP`:

```
echo 'z /sys/devices/virtual/powercap/intel-rapl/intel-rapl:*/energy_uj 0440 root GROUP' | sudo tee /etc/tmpfiles.d/atfpm-energy.conf
sudo systemd-tmpfiles --create /etc/tmpfiles.d/atfpm-energy.conf
```

Choose a group of people you trust, since exact readings can reveal something about what other programs compute.

**Estimated.** Without counters, set `ATFPM_CPU_WATTS` to the power of all processors together, such as the TDP in their data sheet. The
energy is then the CPU time times the power of one thread, which is only a rough value. It is shown with the word "about".

The experience keeps measured values only, in `energyJoule`. An estimate would add nothing, since `cpuSeconds` is kept.

## Agents and transfer learning

```python
from atfpm.agent import AtfpmAgent

agent = AtfpmAgent()                                       # asks in the terminal before the full run
result = agent.mine("database.txt", minSup=0.05, maxPer=100, maxRuntime=60, maxMemory=2000)
result = agent.run("database.txt", "periodic patterns with maxPer 100, about 200 patterns")     # minSup is advised
result = agent.run(table, units="µg/m³", request="frequent patterns")      # a table of numbers: also the fuzzy terms
print(result.summary(), result.patterns())
```

In a terminal: `python -m atfpm.agent database.txt "periodic patterns with maxPer 100"`. `python -m atfpm.agent --history` lists the
experiments so far.

The behaviour follows `PAMI.agent`: the plan is approved before the full run, runs take place in a separate process with
limits of time and memory, a result is checked independently, and every number in the report cites an entry of a ledger.

| Agent | Task |
|---|---|
| Dataset | profiles the data; proposes membership functions for a table of numbers |
| Requirement | turns a request into a task: by rules, or with a language model |
| Configuration | transfers thresholds and execution settings from the experience |
| Optimization | adapts the settings with a few trial runs on a sample, if the full run is long enough to pay for them |
| Execution | runs the search in its own process and measures it |
| Monitoring | classifies failures (algorithmic, infrastructure, invalid) and decides on a retry |
| Validation | recomputes the result without the engine; `exact` means proven neither wrong nor incomplete |
| Reporting | writes the report and explains patterns with computed numbers only |
| Learning | stores every run, and the membership functions that a person approved |

**Two kinds of parameters.** Thresholds and membership functions define the result. They are proposed and approved, never
tuned for speed. Only execution settings, which cannot change the patterns, are optimised.

**Transfer learning.** Each kind of knowledge can abstain if no earlier dataset is similar enough:

| Knowledge | Method |
|---|---|
| membership functions | the nearest earlier attribute by quantiles; same unit: boundaries kept, else moved to the same quantiles |
| `minSup` for a wanted number of patterns | a learned curve, corrected after every run by the error that the run reveals |
| execution settings | a model of the earlier runs, plus a Gaussian process of its errors on the new dataset (Bayesian optimisation) |

**What is stored.** Every run through the agents, trial runs included, becomes one record with the same fields for all algorithms. A
direct call of `atfpm.mine` or a function of `atfpm.patterns` stores the same record once you have decided so with
[`setTransferLearning`](#transfer-learning-in-every-function), or after the notice of the
[public server](#sharing-what-was-learned).

| Field | Content |
|---|---|
| `algorithmName` | the function that was called, such as `periodic`, `mineTopK` or `coverage`, or `agent` |
| `features` | 30 numbers on the data, the task and the computer, such as rows, items, row length and its variation, density, item frequencies |
| `hardware` | processor, cores, threads, clock, cache, memory, swap, GPU, operating system; no host name and no serial number |
| `family`, `parameters`, `execution`, `limits` | the kind of patterns, its thresholds, the execution settings with the number of threads, the limits |
| `chosenBy`, `recommended`, `accepted` | who chose each value (user, agent or experiment), what the agent recommended, and whether the user agreed |
| `optional` | which optional features were on and which off, such as `periodicity`, `multithreading` or `galloping` |
| `seconds`, `cpuSeconds`, `peakMemoryMB`, `searchMemoryMB`, `communicationMB`, `energyJoule` | the costs; `energyJoule` only if it was [measured](#energy) |
| `status`, `patterns`, `validation`, `digest` | success or kind of failure, number of patterns, verdict of the independent check, checksum of the result |
| `task`, `source`, `user`, `algorithm`, `version`, `time`, `message` | checksums of the task and the database, and who ran it, when and how |

| File in `~/.cache/atfpm` | Content |
|---|---|
| `experience.sqlite` | your runs, in the table `runs` |
| `server.json` | what the client remembers, such as the last run that was sent |
| `thresholds.npz`, `execution.npz` | the trained models |
| `partitions.json` | the membership functions that a person gave or approved |
| `shared.models.gz` | the models of other computers, if you use a server |
| `asked.json` | when ATFPM asks next for the permission or a rating |

The runs that come with the package are in `atfpm/agent/experience.jsonl.gz`; they have only the features, the settings and the costs.

The models learn from `features`, `execution`, `patterns`, `seconds` and `searchMemoryMB`. They leave out runs whose result was refuted,
and a setting that you replaced is not proposed to you again for that database. The other fields are kept for your own analyses:
`agent.experience.runs()` returns them.

**Daily training and several users.** The models are renewed after new runs. `python -m atfpm.agent.train` does it for a whole group: it
adds the files of other users (`--merge FILE ...`), exchanges runs with a server if there is one, trains, stores the models, and with
`--check` tests on databases that are held out whether your runs improve the prediction. Users who set `ATFPM_HOME` to a common folder
teach the same models at once.

**Compare configurations.** `python -m atfpm.agent.collect a.txt b.txt --minSup 0.1 0.05 --workers 1 2 4 --output runs.csv` runs every
database under every configuration and writes one row per run: the fields above, speedup, efficiency, and which one was the fastest.

**Tuning.** `atfpm-tune` (or `python -m atfpm.tuning`) teaches the models without any data of yours. It draws 24 random databases, by
default with 1,000 to 1,000,000 transactions and 10 to 500 items: fuzzy transactional, temporal, georeferenced transactional and
georeferenced temporal ones. It runs the algorithms that suit each of them at several thresholds, with and without optional
constraints, and compares execution settings for every task. The runs are stored like all others, and the models are trained. In the
end it tells which settings helped or hurt on average, and checks the recommendations on databases that were held out.

```
atfpm-tune --plan                                                        # only show the databases
atfpm-tune --datasets 8 --maxTransactions 20000 --minutes 10             # a short tuning
atfpm-tune --minSup 0.1 0.05 --algorithms frequent periodic --types transactional temporal
```

One progress bar shows the creation of the databases, and another one the mining of each of them. If it is interrupted or its `--minutes` are over, the same command goes on where it stopped. Run it when the computer is otherwise
idle, since the runtimes are measured. Afterwards `atfpm.recommend(database, minSup=0.1)` tells which settings to use for your
data, and `atfpm.mine(database, 0.1, execution="auto")` uses them, unless the run is predicted to take less than 0.2 s with one thread, so that
choosing would cost more than it gains: then the call stays as it is. Constraints such as `maxLength` change the patterns, so that they
are never set for you. In Python, use `atfpm.tuning.tune(atfpm.tuning.Options(datasets=8))`.

**Modes.** `agent.learn(...)` runs a task with many settings to gain experience, `agent.recommend(...)` stops before the
full run, and `Policy(autonomy="full")` works without asking, within the limits.

**Language model.** None is needed. `LocalProvider(url)` uses a local server, and `AnthropicProvider()` uses Claude. A model
gets the request and aggregates, never rows; a remote one needs `Policy(allowRemote=True)`. A threshold that the request
does not state is rejected, and so is an explanation with a number that was not computed.

**Pursue a goal.** `agent.run` makes one experiment. `agent.pursue` goes on until a goal is reached: after every experiment it observes
the outcome, decides on the next action, and acts. The language model decides, if there is one, else rules do. If your thresholds
gave no patterns or needed too much time, it proposes others, and changes them only after your approval, whatever the autonomy.

```python
found = agent.pursue("database.txt", "periodic patterns with maxPer 100 and minSup 0.9", maxSteps=5)
print(found.summary())                                     # every step with its outcome, decision and reason
```

With a language model, the execution setting of a run of more than about ten seconds is also reviewed: the model chooses among the best settings that transfer learning
proposes, and can neither invent one nor take one that is predicted to be more than 15% worse. Whether its choice is better than
that of the learned model has not been measured.

### Transfer learning in every function

The mining functions take part themselves, in a script, in Jupyter or in Colab. One call decides how, for all of them and for the
agents, and is remembered on the computer:

```python
import atfpm

atfpm.setTransferLearning(
    model="latest+local",                                  # learn from the newest model of the server and from your own runs
    statistics="server",                                   # keep the facts about every run here, and send the model they teach
    sendEvery="call",                                      # soon after every run, in the background
    server="https://atfpm.example.org",                    # or an IP address
    autoConfigure=True,                                    # use the settings that were learned
    collectData=False)                                     # True: also send anonymous facts about every run

patterns = atfpm.patterns.periodic(database, minSup=0.1, maxPer=24)
patterns = atfpm.mine(database, minSup=0.1, share=False)   # this run is neither kept nor sent
```

| Argument | Values |
|---|---|
| `model` | `"available"`: what is on this computer; `"latest"`: the newest model of the server; `"latest+local"`: that and your own runs; `"none"` |
| `statistics` | `"server"`: kept here, and the model that they teach is sent; `"local"`: only kept here; `"agents"`: only those of the agents are kept; `"none"` |
| `sendEvery` | `"call"`, `"hour"`, `"day"`, or `"manual"`, which waits for `atfpm.syncTransferLearning()` |
| `server` | URL, name or IP address; without a port, 8765 is used unless a URL is given |
| `token`, `certificate`, `insecure` | for a private server; its own certificate; allow an unencrypted connection |
| `refreshHours` | how often to look for a newer model (24) |
| `autoConfigure` | choose the execution settings of every run; they change the runtime and the memory, never the patterns |
| `collectData` | with `statistics="server"`: also send anonymous facts about every run. Only after a yes |

**The configuration.** These settings are kept in a text file, `~/.config/atfpm/atfpm.conf`, which you can also edit. The program
`atfpm-conf` (or `python -m atfpm.conf`) shows and changes it:

```
atfpm-conf                                          # what is in force, and where each value comes from
atfpm-conf set model=latest statistics=local        # permanently
atfpm-conf set --conf my.conf statistics=none       # make or change another file
atfpm-conf load my.conf                             # take it over permanently
atfpm-conf run my.conf -- python script.py          # use it only for this program
```

In Python, `atfpm.setTransferLearning(conf="my.conf")` takes a file over permanently, and `atfpm.conf.use("my.conf")` uses it until the
program ends, or until the end of a `with` block; the permanent file is not changed. Runs that are made under temporary settings
are never sent later because of the permanent ones. `atfpm-conf keys` lists all settings. Those of the section `[server]` are for
`python -m atfpm.agent.server`, which also takes `--conf FILE`. Tokens and keys do not belong in the file. If it has a mistake, a
message says so, and nothing is kept or sent until it is corrected.

`atfpm.transferLearning()` shows the settings. `ATFPM_SERVER_URL` in the environment names a server without any call, which suits
Colab. An error in recording or sending never stops a search, and recording takes at most about a tenth of the mining time.

`atfpm.recommend(database, minSup=0.1)` returns the best execution setting with the reason, and how users of similar data set the
optional constraints. A constraint changes the patterns, so that it is only shown and never applied. The models need
`atfpm[agent]`; without it, the server is asked if you allow facts about runs to be sent.

### Sharing what was learned

**Models, not data.** Every computer trains small decision trees on its own runs and sends these. The server hands out the models of
all computers together, and each computer combines them with its own. A model holds no run, row, name or checksum; each of its values is a
mean of at least three runs, and it is only made from 20 tasks on. It is a summary, not a mathematical guarantee of anonymity. In a test on
24 synthetic databases, three computers sent models: on databases that nobody had seen, the recommended settings were 1.86 times as fast as
one thread, compared with 1.14 without exchange and 1.94 if all runs had been pooled.

**Facts about runs need your permission.** With a yes, anonymous facts about every run are sent, too: the size and shape of the data,
thresholds, settings, runtime, memory, energy and hardware. Without it, they stay on your computer. The server never hands them out.

```
atfpm-privacy                # read what it is about, and answer
atfpm-privacy preview        # see exactly what would be sent
atfpm-privacy no             # change your mind; or: yes
atfpm-privacy ask off        # never ask after a task
```

ATFPM also asks by itself, at a random time after some days and only when a task is done: for this permission, at most three times, and now
and then for a rating from 1 to 5. It asks only in a terminal with a person, and goes on after 30 seconds without an answer. A notebook shows
a line instead. `ATFPM_ASK=off` switches the questions off.

Uploads and downloads are separate: with uploads off, the updated models still arrive.

| Mode | Command | Upload | Download |
|---|---|---|---|
| share and receive | `python -m atfpm.agent.client mode bidirectional` | yes | yes |
| only receive | `python -m atfpm.agent.client mode download-only` | no | yes |
| only share | `python -m atfpm.agent.client mode upload-only` | yes | no |
| alone | `python -m atfpm.agent.client mode isolated` | no | no |

Before the first use, `python -m atfpm.agent.client connect https://atfpm.example.org` names the server and starts in the first mode.
While connected, a new model is sent after 10% more runs, at most once an hour, and the models of others are fetched once a day. The facts
about runs are the fields above without `user`, `time`, `message` and `digest`. Rows, labels, file names and patterns are never sent.
`ATFPM_UPLOAD=off` or `DO_NOT_TRACK=1` in the environment also switches uploads off.

**The public server** is `https://everest.u-aizu.ac.jp/atfpm`, run by the authors at the University of Aizu. It is the default as long as you have
decided nothing: the first run shows a notice that says what is shared and how to switch it off, and nothing is sent before the run
after that notice. `atfpm.setTransferLearning("available", "local")` keeps everything on your computer, and
`atfpm.setTransferLearning("latest", "local")` receives the models without sending anything.

A server for a group, with a token that its clients also put into `ATFPM_SERVER_TOKEN`:

```
pip install "atfpm[server]"
export ATFPM_SERVER_TOKEN=a-long-random-text
python -m atfpm.agent.server --folder atfpm-data --host 0.0.0.0 --tls-cert cert.pem --tls-key key.pem
```

It encrypts every run in `atfpm-data/pool.sqlite`. Keep a copy of its key, `~/.config/atfpm/server.key`, in another place: without the key
the runs are lost. `--persist FOLDER` writes every upload to a second folder before it is confirmed, for hosts whose disk is emptied at a restart, and
[`deploy/huggingface`](https://github.com/veenaRage/atfpm/tree/main/deploy/huggingface) puts such a server on Hugging Face (a PRO plan is
needed). The [server guide](https://veenarage.github.io/atfpm/server.html) explains a server for everyone that runs continuously.
Whether the models of many real users improve the recommendations has not been measured yet.

### Does the transfer help?

Nine sources (six synthetic families; blocks of PM2.5, vegetation and rain data) were each held out in turn, and the models
were trained on the others ([`benchmarks/evaluate_transfer.py`](https://github.com/veenaRage/atfpm/blob/main/benchmarks/evaluate_transfer.py)).

| Question | Transfer | Without | Best possible |
|---|---|---|---|
| Runs until `minSup` gives the wanted number of patterns (228 searches) | 2.8 | 4.3 (bisection with interpolation) | 1 |
| ... for georeferenced patterns (260 searches) | 2.5 | 4.0 | 1 |
| Runtime relative to the default settings (95 tasks, geometric mean) | 0.79 | 0.77 (same model without dataset features) | 0.53 |
| ... for the 15 tasks of 0.5 s or more | 0.45 | 0.42 | 0.31 |
| ... for georeferenced patterns (92 tasks) | 0.86 | 0.89 | 0.62 |
| Tasks that became more than 5% slower (of 95 and 92) | 2 and 2 | 28 and 34 | 0 |

For `minSup`, the transfer saves about a third of the runs. For execution settings, knowing the dataset does not make the average
run faster than one fixed learned setting; its benefit is that it rarely makes a run slower.

The averages count only searches in which both methods met the goal. The settings of the search, such as the similarity
limit, were chosen while looking at these sources, so new data may give a smaller gain. The runtimes were measured on one shared
computer with at most 4 threads, and most of the gain in runtime comes from the number of threads. The
runs that come with the package hold no coverage patterns: there the agent uses defaults until it has runs of your own.
The transfer of membership functions has been tested for correctness, but not for its benefit to users.

**Future work:** secure federated aggregation, in which the runs themselves would stay with the clients and which should follow only
after the central model is validated on more real data; GPU and distributed execution.

## Synthetic databases

`atfpm.data.generators` draws random fuzzy databases. The same parameters and `seed` give the same database as in PAMI.

| Generator | Timestamps | Places as items |
|---|---|---|
| `FuzzyTransactionalDatabase` | no | no |
| `FuzzyTemporalDatabase` | yes | no |
| `FuzzyGeoReferentialTransactionalDatabase` | no | yes |
| `FuzzyGeoReferentialTemporalDatabase` | yes | yes |

```python
from atfpm.data.generators import FuzzyGeoReferentialTemporalDatabase
from atfpm.patterns import georeferencedPeriodic

generator = FuzzyGeoReferentialTemporalDatabase(databaseSize=1000, numItems=20, maxItemsPerTransaction=8,
                                                x1=0, y1=0, x2=10, y2=10, seed=1)
database = generator.create()
neighbours = generator.createNeighbours(maxDist=3)
print(georeferencedPeriodic(database, neighbours, minSup=0.015, maxPer=100))
generator.save("database.txt")
generator.saveNeighbours("neighbours.txt", maxDist=3)
```

These items are independent of each other. `atfpm.data.synthetic.familyDatabase` makes data with a structure, such as groups of similar
sensors or a daily cycle. The [notebook](https://veenarage.github.io/atfpm/notebooks/12_synthetic_databases.html) shows all of them.

## Where PAMI's programs went

| PAMI | ATFPM |
|---|---|
| `MFFIMiner` | `mine(db, minSup)` |
| `FFIMiner` | `mine(db, minSup, termsPerItem=1)` |
| `FCPGrowth` | `mine(db, minSup, minAllConf=..., termsPerItem=1)` after `fuzzifyFile(path, CLASSIC)` |
| `FPFPMiner` | `mine(db, minSup, maxPer=..., termsPerItem=1)` |
| `FPPFPMiner` | `mine(db, minSup, maxIAT=..., minPS=..., termsPerItem=1)` |
| `FPPFPTwoPhase` | `baselines.twoPhase(...)` |
| `F3PMiner` | `mine(db, minSup, termsPerItem=1)` on a segmented database |
| `FFSPMiner`, `FGPFPMiner` | `mine(db, minSup, neighbours=..., [maxPer=...,] termsPerItem=1)` |
| `FuzzyCMine` | `mineCoverage(db, minRF, minCS, maxOR)` |
| `transactionalToFuzzy`, `temporalToFuzzy`, `utilityToFuzzy`, `convertMultiTSIntoFuzzy` | `fuzzifyFile(path, partition, layout)` |
| `FuzzyDatabase`, `MultipleTimeSeriesFuzzyDatabaseStats` (statistics) | `profile(db)` |
| `FuzzyDatabase` (generator) | `data.generators.FuzzyTransactionalDatabase` |
| `FuzzyTemporalDatabase`, `FuzzyGeoReferentialTransactionalDatabase`, `FuzzyGeoReferentialTemporalDatabase` | the same names in `data.generators` |
| `visualizeFuzzyPatterns` | `visualise.patternMap` |
| the six `cu...` programs (CUDA) | not ported; the same patterns are found on the CPU |

## Differences from PAMI

- All terms of an item are kept by default. PAMI's default, the strongest term only, is `termsPerItem=1`.
- `maxPer` is always a duration. A float `maxPer` was a proportion of the number of rows in `FPFPMiner`.
- A float `minSup` is always a proportion, also in the spatial families.
- A neighbourhood must be symmetric, or `asymmetric="either"` or `"mutual"` must say how to read it.
- `Point(139.7 35.6)` without a term is one item; PAMI cuts it at the full stop.
- Degrees are exact up to nine decimals and rounded beyond.
- Fuzzification does not round the degrees; PAMI's converters round to two decimals.

## Structure of the package

| Package | Content |
|---|---|
| `atfpm.data` | the fuzzy database (transactional, temporal, segmented), neighbourhoods (files or distances), profile, public and synthetic data |
| `atfpm.fuzzify` | membership functions, and conversion of tables and files of quantities |
| `atfpm.patterns` | the pattern mining algorithms, one file for each, such as `frequent.py` |
| `atfpm.engine` | the two searches (co-occurrence, coverage), top-k, exact arithmetic, results |
| `atfpm.agent` | the agents, transfer learning, validation, experience, the server and its clients, and command line |
| `atfpm.tuning` | the program `atfpm-tune`, which trains the transfer models on random databases |
| `atfpm.privacy`, `atfpm.asking`, `atfpm.feedback` | the permission to send facts about runs; the questions after a task; the feedback form |
| `atfpm.baselines`, `atfpm.visualise` | methods for ablation studies; figures and maps |

An early experiment is in `prototype/`; it is not part of the package.

## Development

[CONTRIBUTING.md](https://github.com/veenaRage/atfpm/blob/main/CONTRIBUTING.md) explains how to set up, test and propose a change, and
[CHANGELOG.md](https://github.com/veenaRage/atfpm/blob/main/CHANGELOG.md) lists what changed.

`tests/cases/*.json` holds small databases with parameters and expected results for every algorithm. The results come from an
independent enumeration (`tests/make_cases.py`), not from ATFPM. `ATFPM_NOTEBOOKS=1 python -m pytest tests/test_notebooks.py` also
runs the notebooks, which downloads data. `.github/workflows/tests.yml` runs the tests on Python 3.12 and 3.14.

`python -m pytest` compares every combination of constraints with an enumeration of the definitions, and all miners above with recorded
results of PAMI (`benchmarks/pami_reference.py`).

### Releases

Every push to `main` is released by `.github/workflows/publish.yml`: if the tests pass, the package goes to TestPyPI, is installed
from there and tried, and then goes to PyPI. The version is the `MAJOR.MINOR` of `pyproject.toml` followed by the number of
commits, so it grows by itself. To release from your own computer, with your tokens in `~/.pypirc`, run `./release.sh`;
`./release.sh --help` lists the options. The workflow needs the repository secrets `TEST_PYPI_API_TOKEN` and `PYPI_API_TOKEN`.

## Feedback

`python -m atfpm feedback` or the button "Give feedback" on the [website](https://veenarage.github.io/atfpm/) opens a [form on GitHub](https://github.com/veenaRage/atfpm/issues/new?template=feedback.yml). Your answer is saved there
as a public issue, and only after you press the button of the form. You need a GitHub account.

## Licence

ATFPM is free software under the [GNU Affero General Public License, version 3](https://github.com/veenaRage/atfpm/blob/main/LICENSE).
