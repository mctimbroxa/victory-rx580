//! Executable memory near a mapped image, and in-place code patching.
//!
//! Taken from larp's `larp-loader` (`tls.rs`), where the Ivy Bridge
//! translator was written: a code slab within `rel32` reach of the title's
//! image (for trampolines), and a helper that makes code writable for a patch.

use std::ffi::c_void;

use anyhow::{Result, bail};
use windows_sys::Win32::System::Diagnostics::Debug::FlushInstructionCache;
use windows_sys::Win32::System::Memory::{
    MEM_COMMIT, MEM_RESERVE, PAGE_EXECUTE_READ, PAGE_EXECUTE_READWRITE, PAGE_READWRITE,
    VirtualAlloc, VirtualProtect,
};
use windows_sys::Win32::System::Threading::GetCurrentProcess;

/// `len` writable, zeroed bytes within `rel32` reach of `[base, base +
/// size)`, leaked like [`near`]'s page.
pub(crate) fn near_block(base: usize, size: usize, len: usize) -> Result<*mut u8> {
    const GRANULE: usize = 0x1_0000;
    // The search spans 1 GiB each side, so every call site stays in reach.
    if size >= 1 << 30 {
        bail!("image too large for a page of ours within rel32 reach");
    }
    let above = (base + size).next_multiple_of(GRANULE);
    for k in 0..(1usize << 14) {
        for hint in [
            base.checked_sub(len.next_multiple_of(GRANULE) + k * GRANULE),
            Some(above + k * GRANULE),
        ] {
            let Some(hint) = hint else { continue };
            // SAFETY: a fresh allocation at a free address, or null.
            let p = unsafe {
                VirtualAlloc(
                    hint as *const c_void,
                    len,
                    MEM_COMMIT | MEM_RESERVE,
                    PAGE_READWRITE,
                )
            };
            if !p.is_null() {
                return Ok(p.cast());
            }
        }
    }
    bail!("no free page near the image")
}

/// A heap-leaked executable code slab allocated within `rel32` reach of a
/// mapped image. Starts read-write so callers can populate trampolines and
/// transitions to `PAGE_EXECUTE_READ` via [`CodeSlab::seal`].
pub struct CodeSlab {
    ptr: *mut u8,
    cap: usize,
}

// SAFETY: `CodeSlab` uniquely owns its allocation until sealed; once sealed
// it is immutable `PAGE_EXECUTE_READ` memory for the life of the process.
unsafe impl Send for CodeSlab {}
unsafe impl Sync for CodeSlab {}

impl CodeSlab {
    /// Allocates `cap` read-write bytes within `rel32` reach of
    /// `[base, base + size)`.
    pub fn alloc_near(base: usize, size: usize, cap: usize) -> Result<Self> {
        let ptr = near_block(base, size, cap)?;
        Ok(Self { ptr, cap })
    }

    /// Base virtual address of the slab.
    #[must_use]
    pub fn base_addr(&self) -> usize {
        self.ptr as usize
    }

    /// Total byte capacity of the slab.
    #[must_use]
    pub fn cap(&self) -> usize {
        self.cap
    }

    /// Mutable view of the unsealed slab for writing trampoline bytes.
    pub fn as_mut_slice(&mut self) -> &mut [u8] {
        // SAFETY: `self.ptr` points to `self.cap` committed `PAGE_READWRITE` bytes
        // and `&mut self` guarantees exclusive access prior to sealing.
        unsafe { std::slice::from_raw_parts_mut(self.ptr, self.cap) }
    }

    /// Marks the slab `PAGE_EXECUTE_READ`, flushes the instruction cache over
    /// `used` bytes, and leaks it for the lifetime of the process.
    pub fn seal(self, used: usize) -> Result<()> {
        let mut old = 0;
        // SAFETY: `self.ptr..self.ptr + self.cap` is our committed allocation.
        if unsafe { VirtualProtect(self.ptr as _, self.cap, PAGE_EXECUTE_READ, &mut old) } == 0 {
            bail!(
                "VirtualProtect(CodeSlab seal) failed: {}",
                std::io::Error::last_os_error()
            );
        }
        let flush_len = used.min(self.cap);
        if flush_len > 0 {
            // SAFETY: code bytes inside our sealed executable slab.
            unsafe {
                FlushInstructionCache(GetCurrentProcess(), self.ptr as _, flush_len);
            }
        }
        std::mem::forget(self);
        Ok(())
    }
}

/// Temporarily makes `addr..addr + len` writable, passes that byte slice to `f`,
/// restores the original page protection, and flushes the instruction cache.
///
/// # Safety
/// `addr..addr + len` must lie within a mapped, committed code region of this
/// process, and no other thread may execute those bytes concurrently.
pub unsafe fn patch_code(
    addr: usize,
    len: usize,
    f: impl FnOnce(&mut [u8]) -> Result<()>,
) -> Result<()> {
    if len == 0 {
        return f(&mut []);
    }
    let mut old = 0;
    // SAFETY: caller guarantees mapped committed region.
    if unsafe { VirtualProtect(addr as _, len, PAGE_EXECUTE_READWRITE, &mut old) } == 0 {
        bail!(
            "VirtualProtect(patch_code rw) failed at {addr:#x}: {}",
            std::io::Error::last_os_error()
        );
    }
    // SAFETY: region is now `PAGE_EXECUTE_READWRITE` and exclusively modified.
    let bytes = unsafe { std::slice::from_raw_parts_mut(addr as *mut u8, len) };
    let res = f(bytes);
    let mut dummy = 0;
    // SAFETY: restoring previous protection on the same region.
    let restore_ok = unsafe { VirtualProtect(addr as _, len, old, &mut dummy) } != 0;
    // SAFETY: flush modified instruction bytes before execution resumes.
    unsafe {
        FlushInstructionCache(GetCurrentProcess(), addr as _, len);
    }
    res?;
    if !restore_ok {
        bail!(
            "VirtualProtect(patch_code restore) failed at {addr:#x}: {}",
            std::io::Error::last_os_error()
        );
    }
    Ok(())
}
