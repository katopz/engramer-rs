# Engramer boundary contract

## Owns

The library owns sparse next-token corrections, exact suffix counts, residual fitting, prompt routing, scoped semantic routing over caller-supplied embeddings, confidence calibration, generation hooks and adapter exchange. Static and incremental SQLite stores use the same row layout. Turso uses a separate rowid database and publishes immutable in-memory snapshots. Each reader owns its connection. Validate rows before applying changes.

## Does not own

The caller owns tokenization, embeddings, model execution, decoding, deployment, device transfers and any verification of new documents. Gradient-trained predictors are out of scope, including upstream's `LogisticHead` and `BytePredictor`: corrections here are solved in closed form and no consumer needs a trained head. Use trusted local database directories and one writer per live database. Keep static snapshots separate from live counts.

## May depend on

| Crate | Scope |
|---|---|
| Rust standard library | Default library, including parallel fitting |
| nalgebra | Optional low-rank projection |
| turso | Optional native Rust store for persistent suffix counts |
| tokio | Runtime for optional Turso tests and benchmarks |
| rayon | Optional parallel scatter into disjoint caller-owned score rows |
| rusqlite | Optional disk storage |
| serde_json | Optional storage and adapter metadata |
| safetensors | Optional tensor exchange |

No sibling dependencies. The isolated bench/native crate alone may use the local engramer library, candle-core, candle-nn, candle-transformers, serde and serde_json for frozen Metal generation.

## Inherited boundaries

The workspace numbering and claim checks live in `../katgpt-rs/scripts`. They are maintenance tools and never enter the Cargo graph.

## Drift ledger

None.
