use std::hint::black_box;

use criterion::{BatchSize, Criterion, criterion_group, criterion_main};
use ferrb_core::rng::StreamRng;
use ferrb_core::storage::{ColumnStore, MemoryColumn};
use ferrb_core::tree::{MinTree8, PriorityTree, SumTree8};

const CAPACITY: usize = 1_000_000;

fn trees(c: &mut Criterion) {
    let mut rng = StreamRng::new(0);
    let (mut sum, mut min) = (SumTree8::new(CAPACITY), MinTree8::new(CAPACITY));
    let writes: Vec<_> = (0..CAPACITY as u32)
        .map(|leaf| (leaf, rng.unit() + 1e-3))
        .collect();
    sum.set_many(&writes);
    min.set_many(&writes);

    c.bench_function("tree/set_sum_and_min", |b| {
        b.iter(|| {
            let (leaf, value) = (rng.below(CAPACITY as u64) as usize, rng.unit());
            sum.set(leaf, value);
            min.set(leaf, value);
        });
    });
    for batch in [512, 16_384] {
        c.bench_function(&format!("tree/sample_{batch}"), |b| {
            b.iter(|| {
                let stratum = sum.root() / f64::from(batch);
                (0..batch)
                    .map(|i| sum.sample_prefix((f64::from(i) + rng.unit()) * stratum))
                    .fold(0, usize::wrapping_add)
            });
        });
        c.bench_function(&format!("tree/set_many_sum_and_min_{batch}"), |b| {
            b.iter_batched_ref(
                || {
                    let mut writes: Vec<_> = (0..batch)
                        .map(|_| (rng.below(CAPACITY as u64) as u32, rng.unit() + 1e-3))
                        .collect();
                    writes.sort_unstable_by_key(|&(leaf, _)| leaf);
                    writes
                },
                |writes| {
                    sum.set_many(writes);
                    min.set_many(writes);
                },
                BatchSize::SmallInput,
            );
        });
    }
}

fn storage(c: &mut Criterion) {
    const ROW: usize = 376 * 4;
    let mut rng = StreamRng::new(1);
    let mut column = MemoryColumn::new(100_000, ROW);
    for slot in 0..column.capacity() {
        column.write_row(slot, &[slot as u8; ROW]);
    }
    let mut dst = vec![0; 512 * ROW];
    c.bench_function("storage/gather_512x1504B", |b| {
        b.iter_batched_ref(
            || {
                (0..512)
                    .map(|_| rng.below(100_000) as u32)
                    .collect::<Vec<_>>()
            },
            |slots| column.gather_rows(black_box(slots), &mut dst),
            BatchSize::SmallInput,
        );
    });
}

criterion_group! {
    name = benches;
    config = Criterion::default()
        .warm_up_time(std::time::Duration::from_millis(300))
        .measurement_time(std::time::Duration::from_secs(1));
    targets = trees, storage
}
criterion_main!(benches);
