use std::{fmt, process::Command};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Os {
    Windows,
    Linux,
    Other,
}

impl Os {
    pub fn release_names(self) -> Option<(&'static str, &'static str)> {
        match self {
            Self::Windows => Some(("windows", "exe")),
            Self::Linux => Some(("linux", "AppImage")),
            Self::Other => None,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Arch {
    X86,
    X64,
    Arm64,
    Other,
}

impl fmt::Display for Arch {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::X86 => "32-bit x86",
            Self::X64 => "x86-64",
            Self::Arm64 => "AArch64",
            Self::Other => "unsupported architecture",
        })
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Tier {
    X64,
    #[cfg_attr(
        not(any(target_arch = "x86", target_arch = "x86_64")),
        allow(dead_code)
    )]
    V3,
    #[cfg_attr(
        not(any(target_arch = "x86", target_arch = "x86_64")),
        allow(dead_code)
    )]
    V4,
    Arm64,
}

impl Tier {
    pub fn asset_label(self) -> &'static str {
        match self {
            Self::X64 => "x86-64",
            Self::V3 => "x86-64-v3",
            Self::V4 => "x86-64-v4",
            Self::Arm64 => "aarch64",
        }
    }

    pub fn arch(self) -> Arch {
        match self {
            Self::Arm64 => Arch::Arm64,
            _ => Arch::X64,
        }
    }
}

#[derive(Clone, Debug)]
pub struct Platform {
    pub os: Os,
    pub native: Arch,
    pub process: Arch,
    pub tiers: Vec<Tier>,
    pub cuda_works: bool,
}

pub const PROCESS_ARCH: Arch = if cfg!(target_arch = "x86_64") {
    Arch::X64
} else if cfg!(target_arch = "x86") {
    Arch::X86
} else if cfg!(target_arch = "aarch64") {
    Arch::Arm64
} else {
    Arch::Other
};

impl Platform {
    pub fn detect() -> Self {
        let os = if cfg!(windows) {
            Os::Windows
        } else if cfg!(target_os = "linux") {
            Os::Linux
        } else {
            Os::Other
        };
        let native = native_arch();
        let mut tiers = Vec::new();
        if native == Arch::Arm64 {
            tiers.push(Tier::Arm64);
        }
        if native == Arch::X64 || PROCESS_ARCH == Arch::X64 || x64_emulation(native) {
            add_x64_tiers(&mut tiers, native);
        }
        if native != Arch::Arm64 && PROCESS_ARCH == Arch::Arm64 {
            tiers.push(Tier::Arm64);
        }
        let can_probe_cuda = os.release_names().is_some()
            && native == PROCESS_ARCH
            && matches!(native, Arch::X64 | Arch::Arm64);
        Self {
            os,
            native,
            process: PROCESS_ARCH,
            tiers,
            cuda_works: can_probe_cuda && cuda_subprocess(),
        }
    }
}

fn add_x64_tiers(tiers: &mut Vec<Tier>, native: Arch) {
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    if native == Arch::X64 || PROCESS_ARCH == Arch::X64 {
        let v3 = std::is_x86_feature_detected!("cmpxchg16b")
            && supports_lahf_sahf()
            && std::is_x86_feature_detected!("popcnt")
            && std::is_x86_feature_detected!("sse3")
            && std::is_x86_feature_detected!("ssse3")
            && std::is_x86_feature_detected!("sse4.1")
            && std::is_x86_feature_detected!("sse4.2")
            && std::is_x86_feature_detected!("avx")
            && std::is_x86_feature_detected!("avx2")
            && std::is_x86_feature_detected!("bmi1")
            && std::is_x86_feature_detected!("bmi2")
            && std::is_x86_feature_detected!("f16c")
            && std::is_x86_feature_detected!("fma")
            && std::is_x86_feature_detected!("lzcnt")
            && std::is_x86_feature_detected!("movbe")
            && std::is_x86_feature_detected!("xsave");
        if v3 {
            let v4 = std::is_x86_feature_detected!("avx512f")
                && std::is_x86_feature_detected!("avx512bw")
                && std::is_x86_feature_detected!("avx512cd")
                && std::is_x86_feature_detected!("avx512dq")
                && std::is_x86_feature_detected!("avx512vl");
            if v4 {
                tiers.push(Tier::V4);
            }
            tiers.push(Tier::V3);
        }
    }
    #[cfg(not(any(target_arch = "x86", target_arch = "x86_64")))]
    let _ = native;
    tiers.push(Tier::X64);
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
fn supports_lahf_sahf() -> bool {
    #[cfg(target_arch = "x86")]
    use std::arch::x86::__cpuid;
    #[cfg(target_arch = "x86_64")]
    use std::arch::x86_64::__cpuid;

    __cpuid(0x8000_0000).eax >= 0x8000_0001 && __cpuid(0x8000_0001).ecx & 1 != 0
}

#[cfg(windows)]
fn native_arch() -> Arch {
    use windows_sys::Win32::System::Threading::{GetCurrentProcess, IsWow64Process2};

    let (mut process, mut native) = (0, 0);
    // Both output pointers are valid and GetCurrentProcess returns a pseudo-handle.
    if unsafe { IsWow64Process2(GetCurrentProcess(), &mut process, &mut native) } == 0 {
        return PROCESS_ARCH;
    }
    match native {
        0x014c => Arch::X86,
        0x8664 => Arch::X64,
        0xaa64 => Arch::Arm64,
        _ => Arch::Other,
    }
}

#[cfg(windows)]
fn x64_emulation(native: Arch) -> bool {
    use windows_sys::Win32::System::LibraryLoader::{GetModuleHandleW, GetProcAddress};

    if native != Arch::Arm64 {
        return false;
    }
    let module_name: Vec<u16> = "kernel32.dll\0".encode_utf16().collect();
    // This export is optional on older Windows releases.
    unsafe {
        let module = GetModuleHandleW(module_name.as_ptr());
        if module.is_null() {
            return false;
        }
        let Some(address) = GetProcAddress(module, c"GetMachineTypeAttributes".as_ptr().cast())
        else {
            return false;
        };
        let machine_attributes: unsafe extern "system" fn(u16, *mut u32) -> i32 =
            std::mem::transmute(address);
        let mut attributes = 0;
        machine_attributes(0x8664, &mut attributes) >= 0 && attributes & 1 != 0
    }
}

#[cfg(target_os = "linux")]
fn native_arch() -> Arch {
    use std::{ffi::CStr, mem::MaybeUninit};

    let mut info = MaybeUninit::<libc::utsname>::uninit();
    // uname fills the struct on success and guarantees a terminated machine name.
    unsafe {
        if libc::uname(info.as_mut_ptr()) != 0 {
            return PROCESS_ARCH;
        }
        match CStr::from_ptr(info.assume_init().machine.as_ptr()).to_bytes() {
            b"x86_64" | b"amd64" => Arch::X64,
            b"i386" | b"i486" | b"i586" | b"i686" => Arch::X86,
            b"aarch64" | b"arm64" => Arch::Arm64,
            _ => Arch::Other,
        }
    }
}

#[cfg(not(any(windows, target_os = "linux")))]
fn native_arch() -> Arch {
    PROCESS_ARCH
}

#[cfg(not(windows))]
fn x64_emulation(_: Arch) -> bool {
    false
}

fn cuda_subprocess() -> bool {
    use std::{
        thread,
        time::{Duration, Instant},
    };

    let Ok(executable) = std::env::current_exe() else {
        return false;
    };
    let mut command = Command::new(executable);
    command.arg("--probe-cuda");
    let Ok(mut child) = command.spawn() else {
        return false;
    };
    let start = Instant::now();
    while start.elapsed() < Duration::from_secs(12) {
        match child.try_wait() {
            Ok(Some(status)) => return status.success(),
            Ok(None) => thread::sleep(Duration::from_millis(50)),
            Err(_) => break,
        }
    }
    let _ = child.kill();
    let _ = child.wait();
    false
}

#[cfg(all(test, target_arch = "x86_64", any(windows, target_os = "linux")))]
mod tests {
    use super::*;

    #[test]
    fn detects_x64_baseline_and_orders_supported_cpu_tiers() {
        let mut tiers = Vec::new();
        add_x64_tiers(&mut tiers, native_arch());
        eprintln!("Available x86-64 tiers: {tiers:?}");
        assert!(matches!(
            tiers.as_slice(),
            [Tier::V4, Tier::V3, Tier::X64] | [Tier::V3, Tier::X64] | [Tier::X64]
        ));
    }
}
