//! Verify Python snapshots and write Rust equivalents into a separate directory.
use engramer::{Memory, disk::SsdMemory};
use std::{env, fs, path::PathBuf};
fn main() -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
    let mut args = env::args_os().skip(1).map(PathBuf::from);
    let input = args.next().ok_or("missing input")?;
    let out = args.next().ok_or("missing output")?;
    let file = "engramer.safetensors";
    let m = Memory::from_safetensors(&fs::read(input.join(file))?, None)?;
    let disk = SsdMemory::open(&input)?;
    for ids in [vec![1, 2], vec![5, 2], vec![0]] {
        assert_eq!(m.lookup(&ids), disk.lookup(&ids)?)
    }
    let fitted = Memory::fit(&[vec![1, 2, 3], vec![5, 2, 4]], 6, 1, 2, 0.05)?;
    fs::create_dir(&out)?;
    fitted.save_ssd(&out)?;
    fs::write(out.join(file), fitted.to_safetensors(None)?)?;
    let live = input.join("live");
    let mut writer = engramer::disk::OnlineMemory::open(&live)?;
    assert_eq!(writer.update(&[vec![5, 2, 4]])?, (5, 6));
    let mut created =
        engramer::disk::OnlineMemory::create(out.join("live"), writer.reader().config())?;
    created.update(&[vec![1, 2, 3]])?;
    Ok(())
}
