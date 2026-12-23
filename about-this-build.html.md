# About this build

This documentation was built on **2026-12-23 20:48 UTC** from commit 5bab2f3 on branch main, for **sonification 0.0.13** (from pyproject.toml).

#### NOTE
Nothing suggests a mismatch: the tree was clean at the commit above, and the documented version is the one on PyPI.

## Source

|                     |                                            |
|---------------------|--------------------------------------------|
| Commit              | 5bab2f38cdfbad51a1d0fa857621dc7b9c78d89c   |
| Branch              | main                                       |
| Tags at this commit | 0.0.13                                     |
| Working tree        | clean                                      |
| Remote              | https://github.com/thorwhalen/sonification |

## Continuous integration

|              |                                                                               |
|--------------|-------------------------------------------------------------------------------|
| Repository   | thorwhalen/sonification                                                       |
| Run          | 51434319324                                                                   |
| Ref          | refs/heads/main                                                               |
| Event commit | 2735d3170458b90ff9f6b52a883759eb5794725b (in the history of the built commit) |

## Tools

|          |         |
|----------|---------|
| epythet  | 0.2.32  |
| Sphinx   | 9.1.1   |
| docutils | 0.22.4  |
| Python   | 3.12.16 |

## Configuration as resolved

|               |                                         |
|---------------|-----------------------------------------|
| theme         | auto (Sphinx theme sphinxawesome_theme) |
| accent        | #874400                                 |
| api_generator | autosummary                             |
| ignore        | tests/, scrap/, examples/               |
| agent_outputs | true                                    |
| aggregates    | md                                      |
| ai_artifacts  | true                                    |

## Package on PyPI

Latest release: 0.0.13, the same as the documented version.

## Reproduce

```bash
git clone https://github.com/thorwhalen/sonification && cd sonification
git checkout 5bab2f38cdfbad51a1d0fa857621dc7b9c78d89c
pip install "epythet==0.2.32"
epythet quickstart . --ignore tests/ scrap/ examples/
```

The same data, for machines: build_info.json (schema version 1).
