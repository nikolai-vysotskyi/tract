use num_traits::Zero;

use crate::{TractError, TractResult};
use std::alloc::*;
use std::cell::RefCell;
use std::fmt::Display;
use std::hash::Hash;
use std::ptr::null_mut;

crate::declare_knob!(
    global TRACT_BLOB_POOL_BYTES,
    usize,
    64 * 1024 * 1024,
    "Per-thread byte cap for reusing freed Blob buffers; 0 disables the pool."
);

const POOL_MIN_BYTES: usize = 4096;

struct PooledBuffer {
    layout: Layout,
    ptr: *mut u8,
}

/// Per-thread free list of raw allocations, capped in bytes. A buffer joins
/// the pool only when its owning `Blob` is dropped, so a pooled entry can
/// never alias a live tensor.
#[derive(Default)]
struct BlobPool {
    free: Vec<PooledBuffer>,
    bytes: usize,
}

impl BlobPool {
    const fn new() -> BlobPool {
        BlobPool { free: Vec::new(), bytes: 0 }
    }

    fn take(&mut self, layout: Layout) -> Option<*mut u8> {
        let pos = self.free.iter().rposition(|buffer| buffer.layout == layout)?;
        let buffer = self.free.remove(pos);
        self.bytes -= buffer.layout.size();
        Some(buffer.ptr)
    }

    /// Takes ownership of `ptr`, deallocating it when it is not worth keeping.
    unsafe fn put(&mut self, layout: Layout, ptr: *mut u8) {
        let limit = TRACT_BLOB_POOL_BYTES.get();
        if limit == 0 || layout.size() > limit {
            unsafe { dealloc(ptr, layout) };
            return;
        }
        while self.bytes + layout.size() > limit {
            let Some(evicted) = (!self.free.is_empty()).then(|| self.free.remove(0)) else {
                unsafe { dealloc(ptr, layout) };
                return;
            };
            self.bytes -= evicted.layout.size();
            unsafe { dealloc(evicted.ptr, evicted.layout) };
        }
        self.bytes += layout.size();
        self.free.push(PooledBuffer { layout, ptr });
    }
}

impl Drop for BlobPool {
    fn drop(&mut self) {
        for buffer in self.free.drain(..) {
            unsafe { dealloc(buffer.ptr, buffer.layout) };
        }
    }
}

thread_local! {
    static POOL: RefCell<BlobPool> = const { RefCell::new(BlobPool::new()) };
}

#[inline]
fn take_pooled(layout: Layout) -> Option<*mut u8> {
    POOL.try_with(|pool| pool.try_borrow_mut().ok().and_then(|mut pool| pool.take(layout)))
        .ok()
        .flatten()
}

#[inline]
fn release_pooled(layout: Layout, ptr: *mut u8) {
    if layout.size() < POOL_MIN_BYTES {
        unsafe { dealloc(ptr, layout) };
        return;
    }
    let pooled = POOL
        .try_with(|pool| {
            let Ok(mut pool) = pool.try_borrow_mut() else {
                return false;
            };
            unsafe { pool.put(layout, ptr) };
            true
        })
        .unwrap_or(false);
    if !pooled {
        unsafe { dealloc(ptr, layout) };
    }
}

#[inline]
unsafe fn allocate(layout: Layout) -> *mut u8 {
    let pooled = if layout.size() >= POOL_MIN_BYTES { take_pooled(layout) } else { None };
    let data = pooled.unwrap_or_else(|| unsafe { alloc(layout) });
    assert!(!data.is_null(), "failed to allocate {layout:?}");
    data
}

#[derive(Eq)]
pub struct Blob {
    layout: std::alloc::Layout,
    data: *mut u8,
}

impl Default for Blob {
    #[inline]
    fn default() -> Blob {
        Blob::from_bytes(&[]).unwrap()
    }
}

impl Clone for Blob {
    #[inline]
    fn clone(&self) -> Self {
        Blob::from_bytes_alignment(self, self.layout.align()).unwrap()
    }
}

impl Drop for Blob {
    #[inline]
    fn drop(&mut self) {
        if !self.data.is_null() {
            release_pooled(self.layout, self.data)
        }
    }
}

impl PartialEq for Blob {
    #[inline]
    fn eq(&self, other: &Self) -> bool {
        self.layout == other.layout && self.as_bytes() == other.as_bytes()
    }
}

impl Hash for Blob {
    #[inline]
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        self.layout.align().hash(state);
        self.as_bytes().hash(state);
    }
}

impl Blob {
    #[inline]
    pub unsafe fn new_for_size_and_align(size: usize, align: usize) -> Blob {
        unsafe { Self::for_layout(Layout::from_size_align_unchecked(size, align)) }
    }

    #[inline]
    pub unsafe fn ensure_size_and_align(&mut self, size: usize, align: usize) {
        if size > self.layout.size() || align > self.layout.align() {
            if !self.data.is_null() {
                release_pooled(self.layout, self.data);
            }
            self.layout = unsafe { Layout::from_size_align_unchecked(size, align) };
            self.data =
                if self.layout.size() > 0 { unsafe { allocate(self.layout) } } else { null_mut() };
        }
    }

    #[inline]
    pub unsafe fn for_layout(layout: Layout) -> Blob {
        let data = if layout.size() > 0 { unsafe { allocate(layout) } } else { null_mut() };
        Blob { layout, data }
    }

    #[inline]
    pub fn from_bytes(s: &[u8]) -> TractResult<Blob> {
        Self::from_bytes_alignment(s, 128)
    }

    #[inline]
    pub fn as_bytes(&self) -> &[u8] {
        if self.data.is_null() {
            &[]
        } else {
            unsafe { std::slice::from_raw_parts(self.data, self.layout.size()) }
        }
    }

    #[inline]
    pub fn as_bytes_mut(&mut self) -> &mut [u8] {
        if self.data.is_null() {
            &mut []
        } else {
            unsafe { std::slice::from_raw_parts_mut(self.data, self.layout.size()) }
        }
    }

    #[inline]
    pub fn from_bytes_alignment(s: &[u8], alignment: usize) -> TractResult<Blob> {
        unsafe {
            let layout = Layout::from_size_align(s.len(), alignment)?;
            let blob = Self::for_layout(layout);
            if s.len() > 0 {
                std::ptr::copy_nonoverlapping(s.as_ptr(), blob.data, s.len());
            }
            Ok(blob)
        }
    }

    #[inline]
    pub fn layout(&self) -> &Layout {
        &self.layout
    }
}

impl std::ops::Deref for Blob {
    type Target = [u8];
    #[inline]
    fn deref(&self) -> &[u8] {
        self.as_bytes()
    }
}

impl std::ops::DerefMut for Blob {
    #[inline]
    fn deref_mut(&mut self) -> &mut [u8] {
        self.as_bytes_mut()
    }
}

impl std::fmt::Display for Blob {
    fn fmt(&self, fmt: &mut std::fmt::Formatter) -> std::fmt::Result {
        assert!(self.data.is_null() == self.layout.size().is_zero());
        write!(
            fmt,
            "Blob of {} bytes (align @{}): {} {}",
            self.len(),
            self.layout.align(),
            String::from_utf8(
                self.iter()
                    .take(20)
                    .copied()
                    .flat_map(std::ascii::escape_default)
                    .collect::<Vec<u8>>()
            )
            .unwrap(),
            if self.len() >= 20 { "[...]" } else { "" }
        )
    }
}

impl std::fmt::Debug for Blob {
    fn fmt(&self, fmt: &mut std::fmt::Formatter) -> std::fmt::Result {
        <Self as Display>::fmt(self, fmt)
    }
}

impl TryFrom<&[u8]> for Blob {
    type Error = TractError;
    #[inline]
    fn try_from(s: &[u8]) -> Result<Blob, Self::Error> {
        Blob::from_bytes(s)
    }
}

unsafe impl Send for Blob {}
unsafe impl Sync for Blob {}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::knobs::KnobScope;

    fn layout(size: usize) -> Layout {
        Layout::from_size_align(size, 64).unwrap()
    }

    #[test]
    fn pool_reuses_same_layout_without_sharing_live_buffers() {
        unsafe {
            let layout = layout(8192);
            let mut a = Blob::for_layout(layout);
            a.as_bytes_mut().fill(0x11);
            let mut b = Blob::for_layout(layout);
            b.as_bytes_mut().fill(0x22);
            assert_ne!(a.data, b.data);
            let a_ptr = a.data;
            drop(a);
            let mut c = Blob::for_layout(layout);
            assert_eq!(c.data, a_ptr);
            assert_eq!(b.as_bytes(), &[0x22; 8192]);
            assert_eq!(c.as_bytes(), &[0x11; 8192]);
            c.as_bytes_mut().fill(0x33);
        }
    }

    #[test]
    fn pool_does_not_alias_a_cloned_blob() {
        unsafe {
            let layout = layout(8192);
            let mut a = Blob::for_layout(layout);
            a.as_bytes_mut().fill(0x44);
            let b = a.clone();
            let b_ptr = b.data;
            let a_ptr = a.data;
            drop(a);
            let c = Blob::for_layout(layout);
            assert_eq!(c.data, a_ptr);
            assert_ne!(c.data, b_ptr);
            assert_eq!(b.as_bytes(), &[0x44; 8192]);
        }
    }

    #[test]
    fn pool_reuses_ensure_size_and_align() {
        unsafe {
            let old = Blob::for_layout(layout(16384));
            let old_ptr = old.data;
            drop(old);
            let mut small = Blob::for_layout(layout(4096));
            small.ensure_size_and_align(16384, 64);
            assert_eq!(small.data, old_ptr);
            assert_eq!(small.layout(), &layout(16384));
        }
    }

    #[test]
    fn pool_can_be_disabled() {
        let scope = KnobScope::for_tests([("TRACT_BLOB_POOL_BYTES", "0")]).unwrap();
        scope.enter(|| unsafe {
            drop(Blob::for_layout(layout(8192)));
            let bytes = POOL.with(|pool| pool.borrow().bytes);
            assert_eq!(bytes, 0);
        });
    }

    #[test]
    fn pool_respects_byte_cap() {
        let scope = KnobScope::for_tests([("TRACT_BLOB_POOL_BYTES", "9000")]).unwrap();
        scope.enter(|| unsafe {
            drop(Blob::for_layout(layout(8192)));
            assert_eq!(POOL.with(|p| (p.borrow().bytes, p.borrow().free.len())), (8192, 1));
            drop(Blob::for_layout(layout(8192)));
            assert_eq!(POOL.with(|p| (p.borrow().bytes, p.borrow().free.len())), (8192, 1));
            drop(Blob::for_layout(layout(16384)));
            assert_eq!(POOL.with(|p| (p.borrow().bytes, p.borrow().free.len())), (8192, 1));
            drop(Blob::for_layout(layout(4096)));
            assert_eq!(POOL.with(|p| (p.borrow().bytes, p.borrow().free.len())), (4096, 1));
        });
    }

    #[test]
    fn pool_skips_small_and_empty_buffers() {
        unsafe {
            drop(Blob::for_layout(layout(1024)));
            drop(Blob::default());
            assert_eq!(POOL.with(|p| (p.borrow().bytes, p.borrow().free.len())), (0, 0));
        }
    }

    #[test]
    fn pools_are_per_thread() {
        let layout = layout(8192);
        let main = unsafe { Blob::for_layout(layout) };
        let main_ptr = main.data as usize;
        drop(main);
        let worker_ptr = std::thread::spawn(move || {
            let blob = unsafe { Blob::for_layout(layout) };
            blob.data as usize
        })
        .join()
        .unwrap();
        assert_ne!(worker_ptr, main_ptr);
        assert_eq!(POOL.with(|p| p.borrow().bytes), 8192);
    }
}
