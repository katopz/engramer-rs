//! Fit a per-suite suffix→option correction table from a token dump
//! (riir-reflex issue 146 — corrections-as-data: the fit lives HERE, the
//! harness only loads the emitted table).
//!
//! Input: the harness `--suffix-dump-cal` dump — one doc per line,
//! whitespace-separated token ids, the gold option's synthetic id LAST
//! (`option_token_base + option_index`); the mass-balance fit reads it as
//! suffix → next-token, so the trailing gold token is the outcome each
//! suffix row prices. The corpus digest comes from the sidecar
//! `<tokens>.blake3` (hex, written by the dumper) and is embedded
//! VERBATIM in the table provenance — the loader re-hashes and refuses a
//! mismatch.
//!
//! Usage:
//!   fit_suite <tokens> <meta> <out.json> --commit <sha> \
//!     [--min N] [--max M] [--l1 F] [--min-count C]
//!
//! Meta file: KEY=VALUE lines (format_version, suite, option_token_base,
//! n_options, held_out_family). Values run to end-of-line (family keys
//! contain spaces).
//!
//! Deterministic: one fit per order (min == max per order, so `lookup`
//! answers EXACT-key rows with no fall-through), BTreeSet key order,
//! rows sorted by (key length, key), entries filtered to option tokens
//! (>= option_token_base). std-only — no features, no new deps.

use engramer::Memory;
use std::collections::BTreeSet;
use std::fs;
use std::process::ExitCode;

fn die(msg: &str) -> ! {
    eprintln!("fit_suite: {msg}");
    std::process::exit(2);
}

fn json_escape_into(out: &mut String, s: &str) {
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out.push('"');
}

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let mut positional: Vec<String> = Vec::new();
    let mut commit: Option<String> = None;
    let mut min: u32 = 1;
    let mut max: u32 = 3;
    let mut l1: f64 = 0.05;
    let mut min_count: u64 = 2;
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--commit" => {
                i += 1;
                commit = Some(
                    args.get(i)
                        .unwrap_or_else(|| die("--commit needs a value"))
                        .clone(),
                );
            }
            "--min" => {
                i += 1;
                min = args
                    .get(i)
                    .unwrap_or_else(|| die("--min needs a value"))
                    .parse()
                    .unwrap_or_else(|_| die("--min: not a number"));
            }
            "--max" => {
                i += 1;
                max = args
                    .get(i)
                    .unwrap_or_else(|| die("--max needs a value"))
                    .parse()
                    .unwrap_or_else(|_| die("--max: not a number"));
            }
            "--l1" => {
                i += 1;
                l1 = args
                    .get(i)
                    .unwrap_or_else(|| die("--l1 needs a value"))
                    .parse()
                    .unwrap_or_else(|_| die("--l1: not a number"));
            }
            "--min-count" => {
                i += 1;
                min_count = args
                    .get(i)
                    .unwrap_or_else(|| die("--min-count needs a value"))
                    .parse()
                    .unwrap_or_else(|_| die("--min-count: not a number"));
            }
            other => positional.push(other.to_string()),
        }
        i += 1;
    }
    if positional.len() != 3 {
        die(
            "usage: fit_suite <tokens> <meta> <out.json> --commit <sha> [--min N --max M --l1 F --min-count C]",
        );
    }
    let commit = commit.unwrap_or_else(|| {
        die("--commit is REQUIRED (the provenance law: a table without its fitting commit refuses)")
    });
    let (tokens_path, meta_path, out_path) = (
        std::path::PathBuf::from(&positional[0]),
        std::path::PathBuf::from(&positional[1]),
        std::path::PathBuf::from(&positional[2]),
    );

    // Meta: KEY=VALUE lines, value runs to end-of-line.
    let meta_src = fs::read_to_string(&meta_path)
        .unwrap_or_else(|e| die(&format!("read {}: {e}", meta_path.display())));
    let mut meta: Vec<(String, String)> = Vec::new();
    for line in meta_src.lines() {
        let line = line.trim_end();
        if line.is_empty() {
            continue;
        }
        let Some((k, v)) = line.split_once('=') else {
            die(&format!(
                "{}: malformed meta line (want KEY=VALUE): {line}",
                meta_path.display()
            ));
        };
        meta.push((k.to_string(), v.to_string()));
    }
    let meta_get =
        |k: &str| -> Option<String> { meta.iter().find(|(mk, _)| mk == k).map(|(_, v)| v.clone()) };
    let suite = meta_get("suite").unwrap_or_else(|| die("meta: missing suite"));
    let option_token_base: u32 = meta_get("option_token_base")
        .unwrap_or_else(|| die("meta: missing option_token_base"))
        .parse()
        .unwrap_or_else(|_| die("meta: option_token_base not a number"));
    let n_options: u32 = meta_get("n_options")
        .unwrap_or_else(|| die("meta: missing n_options"))
        .parse()
        .unwrap_or_else(|_| die("meta: n_options not a number"));
    let held_out_family = meta_get("held_out_family").filter(|s| !s.is_empty() && s != "none");
    if min == 0 || min > max {
        die("--min/--max: want 1 <= min <= max");
    }

    // Corpus digest: the dumper's blake3 sidecar, embedded verbatim.
    let digest_path = tokens_path.with_file_name(format!(
        "{}.blake3",
        tokens_path
            .file_name()
            .unwrap_or_else(|| die("tokens path has no file name"))
            .to_string_lossy()
    ));
    let digest = fs::read_to_string(&digest_path)
        .unwrap_or_else(|e| {
            die(&format!(
                "read blake3 sidecar {}: {e}",
                digest_path.display()
            ))
        })
        .trim()
        .to_string();
    if digest.len() != 64 || !digest.chars().all(|c| c.is_ascii_hexdigit()) {
        die(&format!(
            "{}: not a 64-hex blake3 digest",
            digest_path.display()
        ));
    }

    // Docs: one line per doc, ids whitespace-separated, gold LAST.
    let tokens_src = fs::read_to_string(&tokens_path)
        .unwrap_or_else(|e| die(&format!("read {}: {e}", tokens_path.display())));
    let mut docs: Vec<Vec<u32>> = Vec::new();
    for (ln, line) in tokens_src.lines().enumerate() {
        let line = line.trim();
        if line.is_empty() {
            continue;
        }
        let mut doc: Vec<u32> = Vec::new();
        for tok in line.split_whitespace() {
            let id: u32 = tok.parse().unwrap_or_else(|_| {
                die(&format!(
                    "{} line {}: not a token id: {tok}",
                    tokens_path.display(),
                    ln + 1
                ))
            });
            doc.push(id);
        }
        let vocab_bound = option_token_base + n_options;
        if doc.iter().any(|&t| t >= vocab_bound) {
            die(&format!(
                "{} line {}: token id out of the declared vocab ({vocab_bound})",
                tokens_path.display(),
                ln + 1
            ));
        }
        if *doc
            .last()
            .unwrap_or_else(|| die(&format!("{} line {}: empty", tokens_path.display(), ln + 1)))
            < option_token_base
        {
            die(&format!(
                "{} line {}: the LAST token must be a synthetic option id (>= {option_token_base})",
                tokens_path.display(),
                ln + 1
            ));
        }
        docs.push(doc);
    }
    if docs.is_empty() {
        die(&format!("{}: no docs", tokens_path.display()));
    }
    let vocab = option_token_base + n_options;

    // Keys per order: every window ending immediately before a synthetic
    // option token. BTreeSet = deterministic order, deduped.
    let mut total_entries = 0usize;
    let mut rows_json: Vec<String> = Vec::new();
    for order in min..=max {
        let memory = Memory::fit_with(&docs, vocab, order as usize, order as usize, l1, min_count)
            .unwrap_or_else(|e| die(&format!("fit order {order}: {e}")));
        let mut keys: BTreeSet<Vec<u32>> = BTreeSet::new();
        for doc in &docs {
            for (p, &t) in doc.iter().enumerate() {
                if t >= option_token_base && p >= order as usize {
                    keys.insert(doc[p - order as usize..p].to_vec());
                }
            }
        }
        for key in keys {
            // min == max == order ⇒ lookup answers the EXACT key or empty.
            let row = memory.lookup(&key);
            let entries: Vec<(u32, f32)> = row
                .iter()
                .filter(|(t, _)| *t >= option_token_base)
                .copied()
                .collect();
            if entries.is_empty() {
                continue;
            }
            total_entries += entries.len();
            let mut r = String::new();
            r.push_str("{\"key\":[");
            for (j, id) in key.iter().enumerate() {
                if j > 0 {
                    r.push(',');
                }
                r.push_str(&id.to_string());
            }
            r.push_str("],\"entries\":[");
            for (j, (t, v)) in entries.iter().enumerate() {
                if j > 0 {
                    r.push(',');
                }
                r.push_str(&format!("[{t},{v:.6}]"));
            }
            r.push_str("]}");
            rows_json.push(r);
        }
    }

    let mut out = String::with_capacity(1 << 20);
    out.push_str("{\"format_version\":1,\"suite\":");
    json_escape_into(&mut out, &suite);
    out.push_str(",\"provenance\":{\"tool\":\"engramer-rs/examples/fit_suite.rs\",\"commit\":");
    json_escape_into(&mut out, &commit);
    out.push_str(",\"corpus_digest\":");
    json_escape_into(&mut out, &digest);
    out.push_str(",\"split\":\"cal\",\"n_docs\":");
    out.push_str(&docs.len().to_string());
    out.push_str(",\"held_out_family\":");
    match &held_out_family {
        Some(f) => json_escape_into(&mut out, f),
        None => out.push_str("null"),
    }
    out.push_str(",\"config\":{\"vocab\":");
    out.push_str(&vocab.to_string());
    out.push_str(",\"option_token_base\":");
    out.push_str(&option_token_base.to_string());
    out.push_str(",\"min\":");
    out.push_str(&min.to_string());
    out.push_str(",\"max\":");
    out.push_str(&max.to_string());
    out.push_str(",\"l1\":");
    out.push_str(&format!("{l1}"));
    out.push_str(",\"min_count\":");
    out.push_str(&min_count.to_string());
    out.push_str("}},\"rows\":[");
    for (j, r) in rows_json.iter().enumerate() {
        if j > 0 {
            out.push(',');
        }
        out.push_str(r);
    }
    out.push_str("]}\n");

    fs::write(&out_path, &out)
        .unwrap_or_else(|e| die(&format!("write {}: {e}", out_path.display())));
    println!(
        "fit_suite: {} docs · {} rows · {total_entries} entries · orders {min}..={max} · l1 {l1} · min_count {min_count} → {}",
        docs.len(),
        rows_json.len(),
        out_path.display()
    );
    ExitCode::SUCCESS
}
