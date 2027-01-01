---
title: ATFPM transfer-learning server
emoji: 📊
colorFrom: blue
colorTo: green
sdk: docker
app_port: 7860
license: agpl-3.0
---

The server of [ATFPM](https://github.com/veenaRage/atfpm), which pools facts about runs of fuzzy pattern mining: the size of the
data, thresholds, runtime, memory and hardware. It never receives rows, labels, file names or patterns.

```python
import atfpm
atfpm.setTransferLearning(server="https://THIS-SPACE.hf.space")
```
