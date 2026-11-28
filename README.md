# AUTO-SEC-ML

**Multi-label meta-learning for recommending sets of near-optimal security-allocation strategies on attack graphs.**

> The paper is not yet published.

## Authors

* **Mustafa Abdallah**, School of Applied and Creative Computing, Purdue University
* **Mohammad Ryiad Al-Eiadeh**, College of Engineering and IT, Ajman University. ORCID: [0000-0003-3924-0979](https://orcid.org/0000-0003-3924-0979), m.aleiadeh@ajman.ac.ae

Authors are listed alphabetically; both contributed equally to the implementation.

## Overview

Defenders of interdependent systems must decide how to spread limited security resources over the connections of an attack graph. Many graph-theoretic allocation strategies exist, but no strategy is best for every graph, and evaluating all candidates is computationally expensive. Earlier meta-learning approaches predict a single best strategy, even though several strategies often reach nearly the same cost reduction.

AUTO-SEC-ML instead predicts **sets** of near-optimal strategies for unseen attack graphs. The pipeline runs as follows:

1. A genetic algorithm simulates attacks on each graph.
2. Each of 27 allocation strategies is evaluated, and its cost reduction is recorded in a performance matrix. The 27 strategies are 6 node rankings × 4 structural scopes, plus 3 behavioral strategies.
3. Strategy sets are derived from that matrix.
4. Each graph is represented with interpretable hand-crafted features.
5. Multi-label learners rank the candidate strategies.

Defenders can deploy the predicted set directly, or evaluate only those few candidates instead of searching all 27.

## What this repository provides

| | Content |
|---|---|
| **Raw data** | The attack graphs: a 100-graph real-world testbed (DER, SCADA, E-commerce, VoIP) and a 1000-graph synthetic testbed. |
| **Tabular data** | For every graph, the extracted features (`MetaLearning_*_Graphs.csv`) and the cost-reduction matrix over all 27 strategies (`Performance_Matrix_*_Graphs.csv`). |
| **Hand-crafted feature code (Java)** | GA attack simulation, the allocation strategies and feature extraction. |
| **AUTO-SEC-ML code (Python)** | `auto_sec_ml.py` builds the strategy sets, trains and evaluates the learners. `make_tables.py` generates all tables and figures from the CSVs. |

> **Note on the Java code:** The Java code in this release is the original research implementation. It reproduces the raw data and tabular features provided here. A substantially cleaned and shortened version will be released soon. The update will remove duplicated code and simplify the attack simulation, allocation and feature-extraction modules, without changing the results.

## Hand-crafted features

<!-- Diagram of all stages of the hand-crafted feature pipeline -->
![Hand-crafted feature pipeline](figures/handcrafted_pipeline.png)

Latent embeddings (random walks, skip-gram, GNNs) capture complex structure, but they are opaque, so a defender cannot see *why* a strategy was recommended. We therefore describe each attack graph with **23 domain-driven features**, each with a direct security meaning.

Notation: *V*ₘ is the set of critical assets, deg⁻ the in-degree and deg⁺ the out-degree.

| Group | Feature | Description |
|---|---|---|
| **Size & structure** | `numNodes` | Total number of nodes in the attack graph |
| | `numEdges` | Total number of directed attack transitions |
| | `numEntries` | Number of entry nodes |
| | `numAssets` | Number of critical assets, \|*V*ₘ\| |
| | `frobeniusNorm` | Frobenius norm of the adjacency matrix |
| **Severity & investment** | `graphSeverity` | Overall system severity |
| | `sumInvestments` | Total security investment |
| | `avgInvestments` | Average investment per edge |
| **Asset importance** | `totalAssetLoss` | Total asset loss |
| | `avgAssetLoss` | Average asset loss |
| | `sumAssetRanks` | Total asset importance score |
| | `avgAssetRank` | Average asset importance |
| **Local asset connectivity** | `totalInDegreeEdges` | Total incoming asset edges, Σ deg⁻(*v*ₘ) |
| | `avgInDegreeEdges` | Average incoming edges per asset |
| | `totalOutDegreeEdges` | Total outgoing asset edges |
| | `avgOutDegreeEdges` | Average outgoing edges per asset |
| | `avgAdjacentEdges` | Average adjacent edges per asset, (1/\|*V*ₘ\|) Σ (deg⁻(*v*ₘ) + deg⁺(*v*ₘ)) |
| | `totalMB` | Total Markov blanket connections |
| | `avgMB` | Average Markov blanket size |
| | `totalMinCutEdges` | Total min-cut edges |
| | `avgMinCutEdges` | Average min-cut edges per asset |
| **Global reachability** | `totalAttackPaths` | Total number of attack paths |
| | `avgAttackPaths` | Average attack paths per asset |

## Conclusion and future work

AUTO-SEC-ML reframes strategy selection as a multi-label problem. We evaluate it with combined classification, ranking and security measures, and best-of-set regret is the headline measure.

Recommending a set of strategies reduces regret compared with deploying a single predicted strategy, while the defender evaluates only a small subset of the 27 candidates. Three further results temper this:

* **Ranked single-label is competitive.** At equal set size, a single-label classifier that ranks strategies by class probability is competitive with the multi-label learners.
* **A frequency prior is a strong baseline.** A prior that ignores the graph is as good as or better than the learned models in best-of-set regret. Reporting a frequency prior as a reference should be standard practice in such studies.
* **The contribution is the formulation.** The main value lies in the formulation and its evaluation protocol, not in the learners themselves.

Future work:

* evaluate on testbeds where the best strategy varies more strongly;
* adapt the set size to each graph;
* extend the equal-set-size comparison to larger testbeds;
* measure the wall-clock cost of the allocation strategies;
* quantify the run-to-run variance and path coverage of the genetic algorithm;
* add further ranking methods and probabilistic decision models;
* study how set-valued recommendations can guide behavioral decision-makers.
