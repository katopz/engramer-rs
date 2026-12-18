//! Run as a standalone process. The global counter includes Rayon worker allocations.
use engramer::{Config, generation::Processor, turso_store::TursoStore};
use std::{
    alloc::{GlobalAlloc, Layout, System},
    error::Error,
    fs,
    hint::black_box,
    sync::atomic::{AtomicUsize, Ordering::Relaxed},
    time::Instant,
};

struct Counting;
static ALLOCS: AtomicUsize = AtomicUsize::new(0);
#[global_allocator]
static ALLOCATOR: Counting = Counting;

// SAFETY: System handles every allocation and its corresponding deallocation.
// The counter does not allocate, panic, or change the pointer or layout.
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        ALLOCS.fetch_add(1, Relaxed);
        unsafe { System.alloc(layout) }
    }
    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }
}

const PAIRS: usize = 16;
fn median(mut values: [f64; PAIRS]) -> f64 {
    values.sort_unstable_by(f64::total_cmp);
    (values[PAIRS / 2 - 1] + values[PAIRS / 2]) * 0.5
}
fn measure(reps: usize, mut run: impl FnMut()) -> (f64, usize) {
    let now = Instant::now();
    let before = ALLOCS.load(Relaxed);
    for _ in 0..reps {
        run();
    }
    let allocations = ALLOCS.load(Relaxed) - before;
    let elapsed = now.elapsed().as_nanos();
    assert!(elapsed > 0);
    (elapsed as f64 / reps as f64, allocations)
}

#[tokio::main(flavor = "current_thread")]
async fn main() -> Result<(), Box<dyn Error + Send + Sync>> {
    let path = std::env::temp_dir().join(format!("engramer-batch-{}", std::process::id()));
    fs::create_dir(&path)?;
    let docs: Vec<_> = (1..=64).map(|t| vec![1, 2, 3, 4, 5, t]).collect();
    let mut db = TursoStore::create(
        &path,
        Config {
            vocab: 128,
            min: 1,
            max: 5,
            l1: 0.001,
            min_count: 1,
        },
    )
    .await?;
    db.update(&docs).await?;
    drop(db);
    let db = TursoStore::open(&path).await?;
    let memory = db.snapshot().await?;
    drop(db);
    fs::remove_dir_all(path)?;
    assert_eq!((memory.len(), memory.nnz()), (15, 330));
    let p = Processor::suffix(&memory, 0.75)?;
    let pool = rayon::ThreadPoolBuilder::new().num_threads(4).build()?;
    pool.broadcast(|_| assert!(std::ptr::eq(p.corrections(&[5]), memory.lookup(&[5]))));
    pool.install(|| run_batches(&p));
    Ok(())
}

fn run_batches(p: &Processor<'_>) {
    for batch in [8usize, 128, 1024, 4096] {
        let inputs = [[1, 2, 3, 4, 5], [9, 9, 9, 9, 5], [9; 5], [1, 2, 3, 4, 5]].repeat(batch / 4);
        let mut a = vec![0.0; batch * 128];
        let mut b = a.clone();
        let mut times = [[0f64; 2]; PAIRS];
        let mut allocs = [0; 2];
        let reps = 10_000usize.div_ceil(batch).max(16);
        let mut run = |parallel: bool| {
            if parallel {
                p.apply_batch_parallel(black_box(&inputs), black_box(&mut b), 128)
                    .unwrap();
                black_box(&b);
            } else {
                p.apply_batch(black_box(&inputs), black_box(&mut a), 128)
                    .unwrap();
                black_box(&a);
            }
        };
        for _ in 0..128 {
            run(false);
            run(true);
        }
        for (i, pair) in times.iter_mut().enumerate() {
            for arm in [i % 2, 1 - i % 2] {
                let (ns, n) = measure(reps, || run(arm == 1));
                pair[arm] = ns;
                allocs[arm] += n;
            }
        }
        assert!(a.iter().zip(&b).all(|(x, y)| x.to_bits() == y.to_bits()));
        assert!(a.iter().any(|&x| x != 0.0));
        assert_eq!(allocs, [0, 0], "allocation during warmed CPU scoring");
        for (i, [serial, parallel]) in times.iter().enumerate() {
            println!("pair {batch} {i} {serial:.3} {parallel:.3}");
        }
        let ratios = times.map(|[a, b]| a / b);
        println!(
            "batch {batch} reps {reps} serial_ns {:.1} parallel_ns {:.1} ratio {:.3} wins {}/16 allocs {allocs:?}",
            median(times.map(|pair| pair[0])),
            median(times.map(|pair| pair[1])),
            median(ratios),
            ratios.iter().filter(|&&r| r > 1.).count()
        );
    }
}
