Standalone sparse next-token memory and numerical adapters. Caller owns tokenization, model execution, embeddings and deployment. No workspace dependencies. Optional nalgebra for low-rank matrix operations.
Optional disk storage uses rusqlite and serde_json for the upstream static SQLite layout. Read only trusted local database files. Validate rows before applying any changes.
Optional tensors uses safetensors for static adapter exchange.
