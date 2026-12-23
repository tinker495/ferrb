//! Frame stacks interleaved along the last axis, oldest frame first: `(H, W, C * frames)`.

use crate::schema::{ColumnSpec, PadPolicy};

/// Pixels compared at a time before checking for a mismatch.
const COMPARE_BLOCK: usize = 1024;

#[derive(Clone, Copy, Debug)]
pub(crate) struct FrameLayout {
    /// Bytes one frame contributes to one pixel.
    cell: usize,
    pub(crate) frames: usize,
}

impl FrameLayout {
    /// Layout of a column that stores one frame per step, or `None` if it stores whole rows.
    pub(crate) fn of(spec: &ColumnSpec) -> Option<Self> {
        let frames = usize::from(spec.frame_stack?);
        let channels = spec.shape.last().copied().unwrap_or(1);
        Some(Self {
            cell: channels * spec.dtype.size(),
            frames,
        })
    }

    /// Whether 8-bit grayscale stacks of four allow treating a pixel as one `u32`.
    const fn is_packed_u32(self) -> bool {
        self.cell == 1 && self.frames == 4
    }

    pub(crate) fn extract_newest(self, stack: &[u8], frame: &mut [u8]) {
        if self.is_packed_u32() {
            for (out, pixel) in frame.iter_mut().zip(stack.as_chunks::<4>().0) {
                *out = pixel[3];
            }
            return;
        }
        let older = self.cell * (self.frames - 1);
        let pixels = stack.chunks_exact(self.cell * self.frames);
        for (out, pixel) in frame.chunks_exact_mut(self.cell).zip(pixels) {
            out.copy_from_slice(&pixel[older..]);
        }
    }

    #[cfg(test)]
    pub(crate) fn interleave(self, frames: &[&[u8]], stack: &mut [u8]) {
        if self.is_packed_u32()
            && let [a, b, c, d] = frames
        {
            let pixels = stack.as_chunks_mut::<4>().0.iter_mut();
            for ((((out, a), b), c), d) in pixels.zip(*a).zip(*b).zip(*c).zip(*d) {
                *out = [*a, *b, *c, *d];
            }
            return;
        }
        for (index, pixel) in stack.chunks_exact_mut(self.cell * self.frames).enumerate() {
            let at = index * self.cell;
            for (out, frame) in pixel.chunks_exact_mut(self.cell).zip(frames) {
                out.copy_from_slice(&frame[at..at + self.cell]);
            }
        }
    }

    /// Whether `next` drops the oldest frame of `stack` and appends a new one.
    pub(crate) fn follows(self, stack: &[u8], next: &[u8]) -> bool {
        if self.is_packed_u32() {
            let (stack, next) = (stack.as_chunks::<4>().0, next.as_chunks::<4>().0);
            return stack
                .chunks(COMPARE_BLOCK)
                .zip(next.chunks(COMPARE_BLOCK))
                .all(|(s, n)| {
                    let differing = s.iter().zip(n).fold(0, |bits, (s, n)| {
                        bits | ((u32::from_le_bytes(*s) >> 8)
                            ^ (u32::from_le_bytes(*n) & 0x00FF_FFFF))
                    });
                    differing == 0
                });
        }
        let pixel = self.cell * self.frames;
        stack
            .chunks_exact(pixel)
            .zip(next.chunks_exact(pixel))
            .all(|(s, n)| s[self.cell..] == n[..pixel - self.cell])
    }

    /// Whether `stack` holds a single real frame, the newest, with the others padded.
    pub(crate) fn starts_stream(self, stack: &[u8], pad: PadPolicy) -> bool {
        let older = self.cell * (self.frames - 1);
        match pad {
            // Every frame equals its predecessor exactly when they are all the same.
            PadPolicy::RepeatFirst => self.follows(stack, stack),
            PadPolicy::Zero => stack
                .chunks_exact(self.cell * self.frames)
                .all(|pixel| pixel[..older].iter().all(|&byte| byte == 0)),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::schema::DType;

    /// Grayscale and RGB stacks: the packed path and the general one.
    const LAYOUTS: [(usize, usize); 4] = [(1, 4), (3, 4), (1, 3), (2, 2)];
    const PIXELS: usize = 5000;

    fn frame(cell: usize, seed: usize) -> Vec<u8> {
        (0..PIXELS * cell)
            .map(|i| (i * 31 + seed * 97 + (i >> 5)) as u8)
            .collect()
    }

    fn stack(layout: FrameLayout, seeds: &[usize]) -> Vec<u8> {
        let frames: Vec<_> = seeds.iter().map(|&seed| frame(layout.cell, seed)).collect();
        let mut stack = vec![0; PIXELS * layout.cell * layout.frames];
        layout.interleave(
            &frames.iter().map(Vec::as_slice).collect::<Vec<_>>(),
            &mut stack,
        );
        stack
    }

    #[test]
    fn stacks_round_trip_and_relate() {
        for (cell, frames) in LAYOUTS {
            let layout = FrameLayout { cell, frames };
            let seeds: Vec<_> = (0..frames).collect();
            let current = stack(layout, &seeds);
            // The naive definition of the layout: pixel, then frame, then channel.
            for (i, &byte) in current.iter().enumerate() {
                let (pixel, within) = (i / (cell * frames), i % (cell * frames));
                assert_eq!(
                    byte,
                    frame(cell, within / cell)[pixel * cell + within % cell]
                );
            }
            let mut newest = vec![0; PIXELS * cell];
            layout.extract_newest(&current, &mut newest);
            assert_eq!(newest, frame(cell, frames - 1));

            let shifted = stack(layout, &(1..=frames).collect::<Vec<_>>());
            assert!(layout.follows(&current, &shifted));
            assert!(!layout.follows(&current, &current));
            let mut corrupted = shifted;
            corrupted[(PIXELS - 1) * cell * frames] ^= 1;
            assert!(!layout.follows(&current, &corrupted));

            assert!(layout.starts_stream(&stack(layout, &vec![7; frames]), PadPolicy::RepeatFirst));
            assert!(!layout.starts_stream(&current, PadPolicy::RepeatFirst));
            assert!(!layout.starts_stream(&current, PadPolicy::Zero));
        }
    }

    #[test]
    fn layout_follows_the_stored_shape() {
        let spec = ColumnSpec {
            name: "pixels".into(),
            shape: vec![84, 84, 3],
            dtype: DType::F32,
            frame_stack: Some(4),
        };
        let layout = FrameLayout::of(&spec).unwrap();
        assert_eq!((layout.cell, layout.frames), (12, 4));
        assert!(
            FrameLayout::of(&ColumnSpec {
                frame_stack: None,
                ..spec
            })
            .is_none()
        );
    }
}
