//! Random environment streams, and a naive uncompressed reference for what a ring must hold.
#![allow(dead_code, unreachable_pub)] // Every test binary uses its own subset.

use ferrb_core::replay::{BatchRows, PriorityRows};
use ferrb_core::ring::{RingConfig, RingStore, SlotEvent, StepBatch};
use ferrb_core::rng::StreamRng;
use ferrb_core::schema::{ColumnSpec, DType, PadPolicy, StorageMode, WindowSpec};
use ferrb_core::window::{Outcome, WindowRows};
use std::sync::atomic::AtomicU32;

pub const PIXELS: usize = 3 * 2;
pub const FRAMES: usize = 4;
const STATE_BYTES: usize = 3 * 4;

/// A frame-stacked image next to a plain vector. Uncompressed, the image is a plain column too.
pub fn config(
    workers: usize,
    worker_capacity: usize,
    compress: bool,
    n_step: usize,
    sequence: Option<usize>,
    storage_mode: StorageMode,
) -> RingConfig {
    let pixels = ColumnSpec {
        name: "unified_pixels".into(),
        shape: vec![3, 2, if compress { 1 } else { FRAMES }],
        dtype: DType::U8,
        frame_stack: compress.then_some(FRAMES as u8),
    };
    let state = ColumnSpec {
        name: "unified_state".into(),
        shape: vec![3],
        dtype: DType::F32,
        frame_stack: None,
    };
    RingConfig {
        workers,
        worker_capacity,
        observations: vec![pixels, state],
        action: ColumnSpec {
            name: "action".into(),
            shape: vec![1],
            dtype: DType::I64,
            frame_stack: None,
        },
        n_step,
        gamma: 0.9,
        window: WindowSpec {
            past_obs: if compress { FRAMES } else { 1 },
            future_steps: sequence.unwrap_or(1),
            pad_past: PadPolicy::RepeatFirst,
            mask_future: sequence.is_some(),
        },
        storage_mode,
    }
}

/// What separates a step from the one its worker recorded before.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Gap {
    /// The observation is the one the previous step led to. After an episode end this is
    /// EnvPool's episodic life: the frames go on although the RL episode ended.
    None,
    /// The environment restarted, with or without having signalled an end.
    Reset,
    /// One step in between was not recorded.
    SkippedFrame,
    /// The image goes on but the vector observation does not.
    StateJump,
}

#[derive(Clone, Debug)]
pub struct Step {
    /// Stacked image, then state.
    pub observation: [Vec<u8>; 2],
    /// Unique per environment.
    pub action: i64,
    pub reward: f64,
    pub next_observation: [Vec<u8>; 2],
    pub terminated: bool,
    pub truncated: bool,
    pub gap: Gap,
}

pub struct EnvStream {
    rng: StreamRng,
    pad: PadPolicy,
    /// Oldest first.
    frames: Vec<Vec<u8>>,
    state: Vec<u8>,
    steps: i64,
    ended: bool,
}

impl EnvStream {
    pub fn new(seed: u64, stream: u64, pad: PadPolicy) -> Self {
        let mut rng = StreamRng::split(seed, stream);
        let steps = (rng.next_u64() >> 1) as i64;
        Self {
            rng,
            pad,
            frames: Vec::new(),
            state: Vec::new(),
            steps,
            ended: false,
        }
    }

    fn bytes(&mut self, len: usize) -> Vec<u8> {
        (0..len).map(|_| self.rng.next_u64() as u8).collect()
    }

    fn advance(&mut self) {
        self.frames.remove(0);
        let frame = self.bytes(PIXELS);
        self.frames.push(frame);
        self.state = self.bytes(STATE_BYTES);
    }

    fn observe(&self) -> [Vec<u8>; 2] {
        let stack = (0..PIXELS).flat_map(|pixel| self.frames.iter().map(move |f| f[pixel]));
        [stack.collect(), self.state.clone()]
    }

    pub fn step(&mut self) -> Step {
        let draw = self.rng.below(100);
        let gap = match (self.frames.is_empty(), self.ended, draw) {
            (true, ..) | (_, true, 0..50) | (_, false, 0..2) => Gap::Reset,
            (_, true, 50..70) | (_, false, 2..4) => Gap::SkippedFrame,
            (_, false, 4..6) => Gap::StateJump,
            _ => Gap::None,
        };
        match gap {
            Gap::None => {}
            Gap::Reset => {
                let first = self.bytes(PIXELS);
                let padding = match self.pad {
                    PadPolicy::RepeatFirst => first.clone(),
                    PadPolicy::Zero => vec![0; PIXELS],
                };
                self.frames = vec![padding; FRAMES - 1];
                self.frames.push(first);
                self.state = self.bytes(STATE_BYTES);
            }
            Gap::SkippedFrame => self.advance(),
            Gap::StateJump => self.state = self.bytes(STATE_BYTES),
        }
        let observation = self.observe();
        self.advance();
        self.steps += 1;
        let end = self.rng.below(100);
        let (terminated, truncated) = (end < 5, (4..9).contains(&end));
        self.ended = terminated || truncated;
        Step {
            observation,
            action: self.steps,
            reward: self.rng.unit() * 2.0 - 1.0,
            next_observation: self.observe(),
            terminated,
            truncated,
            gap,
        }
    }
}

#[derive(Clone, Debug)]
pub struct Recorded {
    pub step: Step,
    /// The episode ends here, whether or not the environment said so.
    pub ended: bool,
    pub priority: Option<f64>,
    /// Holds only a frame, to keep the stacks contiguous; never sampled.
    pub filler: bool,
    /// Frames of the worker's stream that this step's stack uses.
    pub depth: usize,
}

/// n-step window of a recorded step.
pub struct Window {
    pub reward: f64,
    pub done: bool,
    /// Step whose `next_observation` the window ends on.
    pub last: usize,
}

/// Every step of every worker, kept forever. Indices are absolute steps.
pub struct Reference {
    pub config: RingConfig,
    pub workers: Vec<Vec<Recorded>>,
}

impl Reference {
    pub fn new(config: RingConfig) -> Self {
        let workers = vec![Vec::new(); config.workers];
        Self { config, workers }
    }

    fn record(&mut self, worker: usize, step: Step, priority: Option<f64>) {
        let steps = &mut self.workers[worker];
        if let Some(previous) = steps.last_mut() {
            previous.ended |= step.gap != Gap::None;
        }
        let compressed = self.config.window.past_obs > 1;
        let grown = |steps: &[Recorded]| steps.last().map_or(1, |s| (s.depth + 1).min(FRAMES));
        if compressed && step.gap == Gap::SkippedFrame {
            let depth = grown(steps);
            steps.push(Recorded {
                step: step.clone(),
                ended: false,
                priority: None,
                filler: true,
                depth,
            });
        }
        let depth = if !compressed || step.gap == Gap::Reset {
            1
        } else {
            grown(steps)
        };
        let ended = step.terminated || step.truncated;
        steps.push(Recorded {
            step,
            ended,
            priority,
            filler: false,
            depth,
        });
    }

    /// Steps still in the ring.
    pub fn held(&self, worker: usize) -> std::ops::Range<usize> {
        let count = self.workers[worker].len();
        count.saturating_sub(self.config.worker_capacity)..count
    }

    pub fn is_ready(&self, worker: usize, abs_step: usize) -> bool {
        let steps = &self.workers[worker];
        let horizon = self.config.horizon();
        let window = &steps[abs_step..steps.len().min(abs_step + horizon)];
        !steps[abs_step].filler
            && abs_step + 1 >= self.held(worker).start + steps[abs_step].depth
            && (window.len() == horizon || window.iter().any(|step| step.ended))
    }

    pub fn window(&self, worker: usize, abs_step: usize) -> Window {
        let steps = &self.workers[worker];
        let (mut reward, mut discount) = (0.0, 1.0);
        let mut last = abs_step;
        for offset in 0..self.config.n_step {
            last = abs_step + offset;
            reward += discount * steps[last].step.reward;
            discount *= self.config.gamma;
            if steps[last].ended {
                break;
            }
        }
        Window {
            reward,
            done: steps[last].ended && steps[last].step.terminated,
            last,
        }
    }
}

/// One recorded step of every worker, some of them masked dummy rows full of garbage.
pub struct Row {
    steps: Vec<Step>,
    mask: Vec<bool>,
    priorities: Option<Vec<f64>>,
}

impl Row {
    pub fn feed<R>(&self, record: impl FnOnce(&StepBatch<'_>) -> R) -> R {
        let steps = &self.steps;
        let column = |pick: fn(&Step) -> &[Vec<u8>; 2], index: usize| -> Vec<u8> {
            steps
                .iter()
                .flat_map(|step| pick(step)[index].iter().copied())
                .collect()
        };
        let observations = [0, 1].map(|index| column(|s| &s.observation, index));
        let next_observations = [0, 1].map(|index| column(|s| &s.next_observation, index));
        record(&StepBatch {
            observations: &observations.each_ref().map(Vec::as_slice),
            actions: &steps
                .iter()
                .flat_map(|s| s.action.to_le_bytes())
                .collect::<Vec<_>>(),
            rewards: &steps.iter().map(|s| s.reward).collect::<Vec<_>>(),
            next_observations: &next_observations.each_ref().map(Vec::as_slice),
            terminated: &steps.iter().map(|s| s.terminated).collect::<Vec<_>>(),
            truncated: &steps.iter().map(|s| s.truncated).collect::<Vec<_>>(),
            store_mask: self.mask.contains(&false).then_some(&self.mask),
            priorities: self.priorities.as_deref(),
        })
    }
}

/// Random environments, and the reference that remembers what they produced.
pub struct Streams {
    pub reference: Reference,
    envs: Vec<EnvStream>,
    rng: StreamRng,
}

impl Streams {
    pub fn new(config: RingConfig, seed: u64) -> Self {
        Self {
            envs: (0..config.workers as u64)
                .map(|worker| EnvStream::new(seed, worker, config.window.pad_past))
                .collect(),
            reference: Reference::new(config),
            rng: StreamRng::split(seed, u64::MAX),
        }
    }

    pub fn step(&mut self) -> Row {
        let workers = self.envs.len();
        let mask: Vec<bool> = (0..workers).map(|_| self.rng.below(10) != 0).collect();
        let priorities: Option<Vec<f64>> =
            (self.rng.below(2) == 0).then(|| (0..workers).map(|_| self.rng.unit()).collect());
        let mut dummies = EnvStream::new(self.rng.next_u64(), 0, PadPolicy::RepeatFirst);
        let steps: Vec<Step> = self
            .envs
            .iter_mut()
            .zip(&mask)
            .map(|(env, &stored)| if stored { env.step() } else { dummies.step() })
            .collect();
        for (worker, step) in steps.iter().enumerate().filter(|(worker, _)| mask[*worker]) {
            let priority = priorities.as_ref().map(|priorities| priorities[worker]);
            self.reference.record(worker, step.clone(), priority);
        }
        Row {
            steps,
            mask,
            priorities,
        }
    }
}

/// Feeds the same random streams to a ring and to its reference.
pub struct Harness {
    pub ring: RingStore,
    pub streams: Streams,
    pub events: Vec<SlotEvent>,
    births: AtomicU32,
}

impl Harness {
    pub fn new(config: RingConfig, seed: u64) -> Self {
        Self {
            ring: RingStore::new(config.clone()),
            streams: Streams::new(config, seed),
            events: Vec::new(),
            births: AtomicU32::new(0),
        }
    }

    pub fn step(&mut self) {
        self.events.clear();
        let workers = self.streams.envs.len();
        self.streams
            .step()
            .feed(|step| {
                self.ring
                    .record(0, 0..workers, step, &self.births, &mut self.events)
            })
            .expect("the streams keep their frame stacks consistent");
    }

    /// Every step still in the ring, with its slot.
    pub fn held(&self) -> impl Iterator<Item = (usize, usize, usize)> {
        let reference = &self.streams.reference;
        (0..reference.config.workers).flat_map(move |worker| {
            reference
                .held(worker)
                .map(move |abs_step| (worker, abs_step, self.ring.slot(worker, abs_step as u64)))
        })
    }
}

/// Owned output buffers of one batch.
#[derive(Clone, Debug, PartialEq)]
pub struct Buffers {
    pub rows: usize,
    window: WindowSpec,
    action_bytes: usize,
    pub observations: Vec<Vec<u8>>,
    pub actions: Vec<u8>,
    pub rewards: Vec<f32>,
    pub next_observations: Vec<Vec<u8>>,
    pub terminateds: Vec<f32>,
    pub sequence_terminateds: Vec<bool>,
    pub filled: Vec<bool>,
    pub weights: Vec<f32>,
    pub indexes: Vec<u64>,
}

fn columns(buffers: &mut [Vec<u8>]) -> Vec<&mut [u8]> {
    buffers.iter_mut().map(Vec::as_mut_slice).collect()
}

impl Buffers {
    pub fn new(
        rows: usize,
        observations: &[ColumnSpec],
        action: &ColumnSpec,
        window: &WindowSpec,
    ) -> Self {
        // Garbage, so that a skipped write shows.
        let garbage = |count: usize| -> Vec<Vec<u8>> {
            observations
                .iter()
                .map(|spec| vec![0xAA; count * spec.stacked_bytes()])
                .collect()
        };
        let steps = rows * window.future_steps;
        Self {
            rows,
            window: *window,
            action_bytes: action.row_bytes(),
            observations: garbage(if window.mask_future {
                steps + rows
            } else {
                rows
            }),
            actions: vec![0xAA; steps * action.row_bytes()],
            rewards: vec![-7.0; steps],
            next_observations: garbage(rows),
            terminateds: vec![-7.0; rows],
            sequence_terminateds: vec![true; steps],
            filled: vec![true; steps],
            weights: vec![-7.0; rows],
            indexes: vec![u64::MAX; rows],
        }
    }

    pub fn window_rows(&mut self) -> WindowRows<'_> {
        self.batch_rows(false).window
    }

    pub fn batch_rows(&mut self, prioritized: bool) -> BatchRows<'_> {
        BatchRows {
            window: WindowRows {
                rows: self.rows,
                observations: columns(&mut self.observations),
                actions: &mut self.actions,
                rewards: &mut self.rewards,
                outcome: if self.window.mask_future {
                    Outcome::Sequence {
                        terminateds: &mut self.sequence_terminateds,
                        filled: &mut self.filled,
                    }
                } else {
                    Outcome::Transition {
                        next_observations: columns(&mut self.next_observations),
                        terminateds: &mut self.terminateds,
                    }
                },
            },
            priority: prioritized.then_some(PriorityRows {
                weights: &mut self.weights,
                indexes: &mut self.indexes,
            }),
        }
    }

    pub fn action(&self, at: usize) -> i64 {
        let bytes = &self.actions[at * self.action_bytes..(at + 1) * self.action_bytes];
        i64::from_le_bytes(bytes.try_into().unwrap())
    }
}

/// A deterministic world whose every observation tells its worker, step and whether it is the
/// final one of an episode, so a sampled row can be checked on its own.
pub mod world {
    use ferrb_core::replay::{PriorityConfig, Replay, ReplayConfig, WeightMode};
    use ferrb_core::ring::{FrameStackError, StepBatch};
    use ferrb_core::schema::{ColumnSpec, DType, PadPolicy, StorageMode, WindowSpec};

    use super::Buffers;

    /// Wide enough that a row torn by a concurrent write would show.
    const WIDTH: usize = 96;
    pub const N_STEP: usize = 3;
    pub const GAMMA: f64 = 0.9;

    pub fn config(
        workers: usize,
        shards: usize,
        capacity: usize,
        alpha: Option<f64>,
    ) -> ReplayConfig {
        ReplayConfig {
            capacity,
            workers,
            shards,
            observations: vec![ColumnSpec {
                name: "unified_obs".into(),
                shape: vec![WIDTH],
                dtype: DType::I32,
                frame_stack: None,
            }],
            action: ColumnSpec {
                name: "action".into(),
                shape: vec![1],
                dtype: DType::I64,
                frame_stack: None,
            },
            n_step: N_STEP,
            gamma: GAMMA,
            window: WindowSpec {
                past_obs: 1,
                future_steps: 1,
                pad_past: PadPolicy::RepeatFirst,
                mask_future: false,
            },
            storage_mode: StorageMode::LinkedRing,
            priority: alpha.map(|alpha| PriorityConfig {
                alpha,
                eps: 1e-6,
                weight_mode: WeightMode::GlobalMin,
            }),
            seed: 0,
        }
    }

    pub fn buffers(rows: usize, config: &ReplayConfig) -> Buffers {
        Buffers::new(rows, &config.observations, &config.action, &config.window)
    }

    fn observation(worker: usize, step: usize, is_final: bool) -> Vec<u8> {
        let header = [worker as i32, step as i32, i32::from(is_final)];
        let body = (3..WIDTH).map(|i| (worker * 7919 + step * 31 + i) as i32);
        header
            .into_iter()
            .chain(body)
            .flat_map(i32::to_le_bytes)
            .collect()
    }

    /// Episode lengths differ per worker; ends alternate between termination and truncation.
    fn end(worker: usize, step: usize) -> Option<bool> {
        let length = 5 + worker % 7;
        (step % length == length - 1).then_some((step / length).is_multiple_of(2))
    }

    fn reward(worker: usize, step: usize) -> f64 {
        ((worker * 13 + step * 7) % 101) as f64
    }

    /// Records step `step` of the workers `first_worker..first_worker + workers`.
    pub fn add(
        replay: &Replay,
        first_worker: usize,
        workers: usize,
        step: usize,
        priorities: Option<&[f64]>,
    ) -> Result<(), FrameStackError> {
        let ids = first_worker..first_worker + workers;
        let rows =
            |make: &dyn Fn(usize) -> Vec<u8>| ids.clone().flat_map(make).collect::<Vec<u8>>();
        let ended = |terminated| -> Vec<bool> {
            ids.clone()
                .map(|worker| end(worker, step) == Some(terminated))
                .collect()
        };
        replay.add(
            first_worker,
            &StepBatch {
                observations: &[&rows(&|worker| observation(worker, step, false))],
                actions: &rows(&|worker| (((worker << 32) | step) as i64).to_le_bytes().to_vec()),
                rewards: &ids
                    .clone()
                    .map(|worker| reward(worker, step))
                    .collect::<Vec<_>>(),
                next_observations: &[&rows(&|worker| {
                    observation(worker, step + 1, end(worker, step).is_some())
                })],
                terminated: &ended(true),
                truncated: &ended(false),
                store_mask: None,
                priorities,
            },
        )
    }

    /// Worker and step of row `row`, after checking that the whole row belongs to that step.
    pub fn check_row(batch: &Buffers, row: usize) -> (usize, usize) {
        let action = batch.action(row);
        let (worker, step) = ((action >> 32) as usize, (action & 0xFFFF_FFFF) as usize);
        let bytes = WIDTH * 4;
        let at = row * bytes..(row + 1) * bytes;
        assert_eq!(
            batch.observations[0][at.clone()],
            observation(worker, step, false)
        );

        let last = (step..step + N_STEP).find(|&s| end(worker, s).is_some());
        let ended = last.and_then(|last| end(worker, last));
        let last = last.unwrap_or(step + N_STEP - 1);
        assert_eq!(
            batch.next_observations[0][at],
            observation(worker, last + 1, ended.is_some()),
            "worker {worker} step {step}"
        );
        let expected = (step..=last)
            .rev()
            .fold(0.0, |sum, s| reward(worker, s) + GAMMA * sum);
        assert!((f64::from(batch.rewards[row]) - expected).abs() < 1e-3);
        assert_eq!(
            batch.terminateds[row],
            f32::from(u8::from(ended == Some(true)))
        );
        (worker, step)
    }
}
