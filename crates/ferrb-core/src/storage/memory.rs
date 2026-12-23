use super::ColumnStore;

const CACHE_LINE: usize = 64;

/// In-memory column whose first row starts on a cache line.
#[derive(Debug)]
pub struct MemoryColumn {
    /// Allocated with one spare cache line and aligned by `start`. An over-aligned allocation
    /// would be zeroed eagerly; this one leaves its pages untouched until a row is written, so
    /// an unfilled buffer costs no resident memory.
    bytes: Box<[u8]>,
    start: usize,
    row_bytes: usize,
    capacity: usize,
}

impl MemoryColumn {
    pub fn new(capacity: usize, row_bytes: usize) -> Self {
        let bytes = vec![0; capacity * row_bytes + CACHE_LINE].into_boxed_slice();
        let start = bytes.as_ptr().align_offset(CACHE_LINE);
        Self {
            bytes,
            start,
            row_bytes,
            capacity,
        }
    }

    fn offset(&self, slot: usize) -> usize {
        debug_assert!(
            slot < self.capacity,
            "slot {slot} outside 0..{}",
            self.capacity
        );
        self.start + slot * self.row_bytes
    }

    pub fn row_mut(&mut self, slot: usize) -> &mut [u8] {
        let offset = self.offset(slot);
        &mut self.bytes[offset..offset + self.row_bytes]
    }
}

impl ColumnStore for MemoryColumn {
    fn row_bytes(&self) -> usize {
        self.row_bytes
    }

    fn capacity(&self) -> usize {
        self.capacity
    }

    fn write_row(&mut self, slot: usize, src: &[u8]) {
        self.row_mut(slot).copy_from_slice(src);
    }

    fn read_row(&self, slot: usize) -> &[u8] {
        let offset = self.offset(slot);
        &self.bytes[offset..offset + self.row_bytes]
    }

    fn gather_rows(&self, slots: &[u32], dst: &mut [u8]) {
        assert_eq!(
            dst.len(),
            slots.len() * self.row_bytes,
            "destination does not fit the rows"
        );
        for (&slot, row) in slots.iter().zip(dst.chunks_exact_mut(self.row_bytes)) {
            row.copy_from_slice(self.read_row(slot as usize));
        }
    }
}

const ROWS_PER_CHUNK: usize = 64;

/// Rows added on demand. Growing never moves the existing ones.
#[derive(Debug)]
pub(crate) struct GrowableRows {
    chunks: Vec<MemoryColumn>,
    row_bytes: usize,
}

impl GrowableRows {
    pub(crate) fn new(row_bytes: usize) -> Self {
        Self {
            chunks: Vec::new(),
            row_bytes,
        }
    }

    pub(crate) fn row(&self, row: usize) -> &[u8] {
        self.chunks[row / ROWS_PER_CHUNK].read_row(row % ROWS_PER_CHUNK)
    }

    /// The row to write, allocated together with every row before it.
    pub(crate) fn row_mut(&mut self, row: usize) -> &mut [u8] {
        while self.chunks.len() <= row / ROWS_PER_CHUNK {
            self.chunks
                .push(MemoryColumn::new(ROWS_PER_CHUNK, self.row_bytes));
        }
        self.chunks[row / ROWS_PER_CHUNK].row_mut(row % ROWS_PER_CHUNK)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rows_start_on_a_cache_line_and_round_trip() {
        for row_bytes in [1, 4, 17 * 4, 376 * 4, 84 * 84] {
            let mut column = MemoryColumn::new(9, row_bytes);
            assert_eq!(column.read_row(0).as_ptr() as usize % CACHE_LINE, 0);
            for slot in 0..9 {
                column.write_row(slot, &vec![slot as u8 + 1; row_bytes]);
            }
            let slots = [8, 0, 3, 3];
            let mut gathered = vec![0; slots.len() * row_bytes];
            column.gather_rows(&slots, &mut gathered);
            for (slot, row) in slots.iter().zip(gathered.chunks_exact(row_bytes)) {
                assert!(row.iter().all(|&byte| byte == *slot as u8 + 1));
            }
        }
    }

    #[test]
    #[should_panic(expected = "source slice length")]
    fn rejects_a_row_of_the_wrong_size() {
        MemoryColumn::new(2, 8).write_row(0, &[0; 7]);
    }
}
