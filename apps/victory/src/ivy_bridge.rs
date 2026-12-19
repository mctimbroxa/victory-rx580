//! Compatibility detection and static binary translation for pre-Haswell
//! Intel CPUs (such as Ivy Bridge / Core i5-3570K) that lack `LZCNT`, `BMI1`,
//! `BMI2`, `AVX2`, or `FMA`.

use crate::ivy_bridge_rewriter::{CpuSupport, rewrite_image};
use anyhow::Result;
use victory_loader::LoadedImage;
use std::sync::OnceLock;

fn detect_cpu_features() -> CpuSupport {
    #[cfg(target_arch = "x86_64")]
    {
        let max_basic = std::arch::x86_64::__cpuid(0).eax;
        let leaf1 = std::arch::x86_64::__cpuid(1);
        let leaf7 = if max_basic >= 7 {
            std::arch::x86_64::__cpuid_count(7, 0)
        } else {
            std::arch::x86_64::CpuidResult { eax: 0, ebx: 0, ecx: 0, edx: 0 }
        };
        let max_ext = std::arch::x86_64::__cpuid(0x8000_0000).eax;
        let ext1 = if max_ext >= 0x8000_0001 {
            std::arch::x86_64::__cpuid(0x8000_0001)
        } else {
            std::arch::x86_64::CpuidResult { eax: 0, ebx: 0, ecx: 0, edx: 0 }
        };
        CpuSupport {
            lzcnt: (ext1.ecx & (1 << 5)) != 0,
            avx2: (leaf7.ebx & (1 << 5)) != 0,
            bmi1: (leaf7.ebx & (1 << 3)) != 0,
            bmi2: (leaf7.ebx & (1 << 8)) != 0,
            fma: (leaf1.ecx & (1 << 12)) != 0,
            movbe: (leaf1.ecx & (1 << 22)) != 0,
            // `clwb`, `clzero` and `monitorx`/`mwaitx` are not the translator's job in
            // Old Wolf: `console_insn` already emulates or patches them on any CPU that
            // lacks them, so they count as supported here. (Otherwise every Intel CPU,
            // AVX2 or not, would have its image rewritten.)
            clwb: true,
            clzero: true,
            monitorx: true,
        }
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        CpuSupport {
            lzcnt: true,
            avx2: true,
            bmi1: true,
            bmi2: true,
            fma: true,
            movbe: true,
            clwb: true,
            clzero: true,
            monitorx: true,
        }
    }
}

pub fn host_support() -> CpuSupport {
    static HOST: OnceLock<CpuSupport> = OnceLock::new();
    *HOST.get_or_init(|| {
        let cpu = detect_cpu_features();
        tracing::info!(
            lzcnt = cpu.lzcnt,
            avx2 = cpu.avx2,
            bmi1 = cpu.bmi1,
            bmi2 = cpu.bmi2,
            fma = cpu.fma,
            movbe = cpu.movbe,
            clwb = cpu.clwb,
            clzero = cpu.clzero,
            monitorx = cpu.monitorx,
            "host CPU instruction support"
        );
        cpu
    })
}

/// Translates unsupported CPU instructions (`LZCNT`, `AVX2`, `BMI1`, `BMI2`,
/// `FMA`) in `image` to pre-Haswell compatible instructions if the host lacks
/// any of them.
///
/// # Safety
/// `image` is mapped and no title thread inside `image` is running yet.
pub unsafe fn install_image(name: &str, image: &LoadedImage) -> Result<()> {
    let cpu = host_support();
    if cpu.all_supported() {
        return Ok(());
    }
    // SAFETY: caller guarantees mapped image before any thread runs inside it.
    let stats = unsafe { rewrite_image(name, image, &cpu)? };
    println!(
        "ivy-bridge     {name}: {} translated ({} in-place, {} trampolines, {} short-islands, {} traps, {} KiB slab in {} ms)",
        stats.total_unsup,
        stats.in_place,
        stats.trampolines,
        stats.short_islands,
        stats.ud2_traps,
        stats.slab_bytes_used >> 10,
        stats.elapsed_ms
    );
    Ok(())
}
