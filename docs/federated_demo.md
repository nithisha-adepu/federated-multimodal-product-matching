# Federated Demo page (`app/federated_demo.py`, `federated/demo.py`)

## Why

A plain "pick two products, see if they match" demo looks like ordinary
matching. The interesting part of this project is **how** the matcher was
built: three stores trained one model together without sharing their
catalogs or labels, and the server never saw a single product. This page
makes that visible, live.

## The page, section by section

| Section | What it shows | Computed by |
|---|---|---|
| Data flow | Stores send weights up, the server sends the averaged model back; the Amazon catalog is public | (diagram) |
| 1. Who holds what | Private products and training pairs per store; the server holds 0. A table proves no private product or labelled pair is held by two stores. Each store has an expander, "Only store_k can see these", with sample titles. | `privacy_checks(clients)` |
| 2. Train together, live | "Run one federated round" starts from an untrained model. Each store trains on its own pairs; the table shows exactly what each store sent: about 231k numbers (911 KB), its pair count, its FedAvg share, and **"own product titles found in it: 0 of ~1,075"** (the sent bytes are searched for every title). The chart shows validation PR-AUC rising each round. | `run_one_round(...)`, `titles_in_update(...)` |
| 3. Match privately | Pick a store and one of **its own** products; the store finds it in the public catalog using the shared model, without the server. You can use the fully trained model or the one from the live rounds. | `match_in_store(...)` |
| What this demo does not claim | Limits, stated plainly (below) | |

Measured on the real data, from an untrained model: validation PR-AUC
0.46 → 0.59 → 0.66 after rounds 1–3 (about 2–4 seconds per round on CPU).

## Suggested demo script

1. **Section 1:** "Three stores, about 1,075 private products each. Open
   store_1's list; store_2 can't see that. The server holds nothing."
2. **Section 2:** click *Run one federated round* 3 times. "This is
   everything the server received: weights and a pair count. We searched
   those bytes for every product title: zero found. Yet the shared model
   gets better every round."
3. **Section 3:** choose store_2 and one of its products, then *Find it in
   the public catalog*. "store_2 matched its private product with a model
   it trained together with two competitors, and nobody saw its catalog."
4. Then **Product Matching** / **Search** to show the final model's quality,
   and **Evaluation** for federated vs centralised vs local-only.

## What it does not claim

- Stores match their products against the **public** catalog. Matching two
  stores' private products against each other, without either revealing
  them, needs secure computation such as private set intersection. That is
  not implemented.
- Model weights can, in theory, leak a little about the training data.
  Secure aggregation and differential privacy would address that; both are
  out of scope.
- All stores run on one machine in this prototype. In a deployment each
  would be its own server and only the weights would cross the network.
