# Changelog

Every push to `main` is released, and the last part of the version counts the commits. This file lists the changes by date.

## 2027-01-01

- Transfer learning exchanges models and no longer facts about runs: every computer sends small decision trees that its runs teach, and the
  server hands out the models of all computers together.
- Facts about runs are only sent after a clear yes. `atfpm-privacy` explains it, asks, shows what would be sent, and changes the answer;
  in Python, use `atfpm.setTransferLearning(collectData=True)`. The server refuses runs from versions that did not ask.
- After a task, ATFPM asks now and then for this permission and for a rating, only in a terminal with a person. `atfpm-privacy ask off`
  ends that.
- `atfpm.syncTransferLearning()` returns `sent`, `sentModel` and `received`. The server has the new addresses `/models` and `/rating`.
- Every algorithm tells the energy of its search: `result.energy` has the joules, and whether they were measured with the counters of the
  processors or estimated from `ATFPM_CPU_WATTS`. Direct calls record a measured value, too; before, only the agents did.
- `energyJoule` is now the part of the run, and no longer that of the whole processors with all other programs.
- `execution="auto"` and `autoConfigure` leave a call as it is if the run is predicted to be short, or if nothing better than the default
  settings is known. Before, such a call was limited to one thread. Choosing takes less than half of the time it took.
- The messages of `atfpm-tune` and `atfpm.recommend` say that they compare with the default settings *with one thread*.

## 2026-12-31

- `atfpm-tune` draws random fuzzy databases of four types, runs the algorithms with many thresholds and settings, and trains the
  transfer models with the results.
- Every algorithm has a file of its own in `atfpm/patterns`, with its definition, its pruning rules and an example. Earlier imports
  such as `from atfpm.patterns.time import periodic` still work.

## 2026-12-29

- `atfpm.setTransferLearning` decides for every mining function and the agents what they learn from, whether the statistics of a run
  are kept or sent, when, and to which server. `share=False` leaves out one call, and `execution="auto"` or `autoConfigure` uses the
  settings that were learned. `atfpm.recommend` only shows them.
- The public server `https://everest.u-aizu.ac.jp/atfpm` is the default, after a notice; nothing is sent before the run that follows it.
- The settings are kept in `~/.config/atfpm/atfpm.conf`. The program `atfpm-conf` shows and changes them, and uses another file for
  one program; `atfpm.conf.use` does so in Python. Settings of earlier versions are taken over.
- Every record names the function that was called in `algorithmName`.
- `agent.pursue` pursues a goal over several experiments; thresholds that the user gave are only changed after approval.
- A language model may choose among the best execution settings.
- The server answers `/recommend`, stores its trained models, and keeps all runs in a second folder with `--persist`.
- `deploy/huggingface` puts the server on Hugging Face.
- Four generators of random fuzzy databases, ported from PAMI, in `atfpm.data.generators`: `FuzzyTransactionalDatabase` (PAMI's
  `FuzzyDatabase`), `FuzzyTemporalDatabase`, `FuzzyGeoReferentialTransactionalDatabase` and `FuzzyGeoReferentialTemporalDatabase`.
- A notebook on synthetic databases.

## 2026-12-28

- Transfer learning between computers: `python -m atfpm.agent.server` pools the runs of its clients in an encrypted file, and
  `python -m atfpm.agent.client` connects to it. Uploads can be switched off while the updated model is still downloaded.
- Four modes for a client: isolated, download-only, upload-only and bidirectional.
- All algorithms record the same facts of a run: also hardware, peak memory, energy where measurable, limits, who chose each value, what
  was recommended and accepted, the verdict of the check, and which optional features were on. Existing files are extended.
- Results, reports and the command line tell which optional features were on and off.
- The user can replace the recommended execution setting; the agents remember it. The settings for coverage patterns are learned, too.
- The trained models are stored. `python -m atfpm.agent.train` renews them daily for one or many users.
- `python -m atfpm.agent.collect` runs databases under many configurations and writes a table of features and results.
- `python -m atfpm feedback` and the website open a feedback form on GitHub.
- Pictures of the framework and of every algorithm, and animations of their use, in `docs/multimedia`.
- Website and README: separate guides for working alone, clients, servers and developers.
- Website: the membership functions show the six PM2.5 categories of the US EPA air quality index.
- The name stands for Agentic Transfer Learning based Fuzzy Pattern Mining.
- The README is rewritten: installation, a quick start with its output, a guide to the pattern families, and the input files.
- Every public class and function has a description.
- `python -m atfpm.agent --history` names the right pattern family for tasks without a request.
- "Same as last time" refers to the right experiment, also if several started within one second.
- The experience of the agents records the pattern family and the thresholds of every run. Existing files are extended.
- Website: descriptions of all figures, an icon, and a readable marker in the dark theme.
- The style check and the tests of the prototype run on GitHub.
- Package page: links, keywords and classifiers.

First release: the project, formerly FANTOM and FATHOM, is published as `atfpm`.
