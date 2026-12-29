//! Shape and layout of the data a replay buffer holds.

/// Element type of a column. The core moves raw bytes, so it only needs the width.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DType {
    U8,
    I32,
    I64,
    F16,
    BF16,
    F32,
    F64,
}

impl DType {
    pub const fn size(self) -> usize {
        match self {
            Self::U8 => 1,
            Self::F16 | Self::BF16 => 2,
            Self::I32 | Self::F32 => 4,
            Self::I64 | Self::F64 => 8,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StorageMode {
    /// Store each observation once; `next_obs` references the following slot, the worker tip or
    /// a boundary row.
    LinkedRing,
    /// Store an explicit `next_obs` row per slot, for dumps whose rows are not contiguous.
    ExplicitNext,
}

/// How a frame stack reaching before the start of its stream is filled.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PadPolicy {
    /// Repeat the first frame, as Gymnasium's `FrameStackObservation` does on reset.
    RepeatFirst,
    Zero,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ColumnSpec {
    pub name: String,
    /// Shape stored per step. A frame-stacked column stores a single frame, e.g. `[84, 84, 1]`.
    pub shape: Vec<usize>,
    pub dtype: DType,
    /// `Some(n)`: one frame is stored per step and `n` are stacked along the last axis on gather.
    pub frame_stack: Option<u8>,
}

impl ColumnSpec {
    /// Bytes stored per step.
    pub fn row_bytes(&self) -> usize {
        self.shape.iter().product::<usize>() * self.dtype.size()
    }

    pub fn stack_len(&self) -> usize {
        self.frame_stack.map_or(1, usize::from)
    }

    /// Bytes of one observation as the caller sees it, with every stacked frame.
    pub fn stacked_bytes(&self) -> usize {
        self.row_bytes() * self.stack_len()
    }
}

/// Steps before a sampled slot that every sample reads. Those after it depend on the call.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct WindowSpec {
    /// Observations up to and including the sampled step: 1, or the frame stack depth.
    pub past_obs: usize,
    pub pad_past: PadPolicy,
}

/// Layout of one observation column in a series, measured in single frames or whole rows.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SeriesSpec {
    pub window: usize,
    /// Start of the second window in a transition. Sequences slide one entry at a time.
    pub next_offset: Option<usize>,
    pub entries: usize,
}

impl SeriesSpec {
    pub fn new(
        window: usize,
        n_step: usize,
        storage_mode: StorageMode,
        length: Option<usize>,
    ) -> Self {
        let (tail, next_offset) = match length {
            Some(length) => (length, None),
            None if storage_mode == StorageMode::LinkedRing && n_step == 1 => (1, Some(1)),
            None => (window, Some(window)),
        };
        Self {
            window,
            next_offset,
            entries: window + tail,
        }
    }
}
