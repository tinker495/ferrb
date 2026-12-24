//! Column storage: fixed-size rows of raw bytes addressed by slot.

mod memory;

pub(crate) use memory::GrowableRows;
pub use memory::MemoryColumn;

pub trait ColumnStore: Send + Sync {
    fn row_bytes(&self) -> usize;
    fn capacity(&self) -> usize;
    fn write_row(&mut self, slot: usize, src: &[u8]);
    fn read_row(&self, slot: usize) -> &[u8];
    /// Copies the rows at `slots`, in order, into the contiguous `dst`.
    fn gather_rows(&self, slots: &[u32], dst: &mut [u8]);
}
