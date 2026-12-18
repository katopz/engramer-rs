use super::Result;
type Docs = Vec<Vec<u32>>;
pub(super) type Fixture = (u32, Docs, Vec<u32>, Vec<[u32; 3]>);

pub(super) fn parse_fixture(bytes: &[u8]) -> Result<Fixture> {
    // Retain the original single-stream format for the technical corpora.
    let (vocab, train, change, test) =
        match serde_json::from_slice::<(u32, Docs, Vec<u32>, Docs)>(bytes) {
            Ok(split) => split,
            Err(_) => {
                let (v, a, b, c): (u32, Vec<u32>, Vec<u32>, Vec<u32>) =
                    serde_json::from_slice(bytes)?;
                (v, vec![a], b, vec![c])
            }
        };
    if train.iter().map(Vec::len).sum::<usize>() != 4096
        || change.len() != 4
        || test.iter().any(|doc| doc.len() < 4)
        || test.iter().map(|doc| doc.len() - 3).sum::<usize>() != 4096
        || train
            .iter()
            .chain(&test)
            .chain([&change])
            .flatten()
            .any(|&id| id >= vocab)
    {
        return Err("invalid corpus fixture".into());
    }
    let queries = test
        .iter()
        .flat_map(|doc| doc.windows(4))
        .map(|w| [w[0], w[1], w[2]])
        .collect();
    Ok((vocab, train, change, queries))
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn never_query_across_documents() -> Result<()> {
        let train = vec![vec![0; 2048], vec![1; 2048]];
        let delta = [0; 4];
        let test = vec![vec![1; 2051], vec![2; 2051]];
        let bytes = serde_json::to_vec(&(3, &train, delta, test))?;
        let (_, docs, _, queries) = parse_fixture(&bytes)?;
        assert_eq!(docs, train);
        assert_eq!(queries.len(), 4096);
        assert_eq!(queries[2047], [1; 3]);
        assert_eq!(queries[2048], [2; 3]);
        for bad in [
            vec![vec![0; 4098]],
            vec![vec![0; 4099], vec![]],
            vec![vec![3; 4099]],
        ] {
            assert!(parse_fixture(&serde_json::to_vec(&(3, &train, delta, bad))?).is_err());
        }
        let single = serde_json::to_vec(&(3, vec![1; 4096], delta, vec![2; 4099]))?;
        assert_eq!(parse_fixture(&single)?.3.len(), 4096);
        Ok(())
    }
}
