Standalone sparse next-token memory and numerical adapters. Caller owns tokenization, model execution, embeddings and deployment. No workspace dependencies. Optional nalgebra for low-rank matrix operations.
Optional disk storage uses rusqlite and serde_json for the upstream static SQLite layout. Read only trusted local database files. Validate rows before applying any changes.
Optional tensors uses safetensors for static adapter exchange.

Incremental storage owns counts and transactional refitting in the same SQLite layout. Each reader owns its connection. The host supplies validated token IDs, isolated directories for snapshots and a single writer per live database.
Generation hooks bind sparse score updates to current beam inputs. The host owns decoding and device transfers. PEFT export produces bytes and leaves deployment to the caller.
The isolated bench/native host owns frozen-model execution and greedy decoding with Candle Metal. No model dependency enters the library.
