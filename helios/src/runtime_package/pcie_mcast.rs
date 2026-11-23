/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! PEX88096 hardware PCIe multicast aperture & 128 MiB-BAR1-aligned receive window support.

use std::ffi::{CStr, c_char, c_void};
use std::fs::OpenOptions;
use std::os::unix::io::AsRawFd;
use std::process::Command;
use std::ptr::null_mut;
use std::sync::{Arc, Mutex, OnceLock};

use crate::Result;

use super::driver::{Access, AllocationProperties, Driver, Handle, Location};
use super::format::invalid;

pub(super) const APERTURE_NAME: &str = "pcie-mcast-aperture";
pub(super) const RECV_NAME: &str = "pcie-mcast-recv";

const MCAST_HOLE_PHYS: i64 = 0x15800000000;
const MCAST_GROUP_MB: usize = 8;
const MCAST_NUM_GROUPS: usize = 16;
const MCAST_WINDOW_BYTES: usize = (MCAST_GROUP_MB * MCAST_NUM_GROUPS) << 20;
const MCAST_CTL_BIN: &str = "/usr/local/sbin/pcie-mcast-ctl";

const CU_MEMHOSTREGISTER_PORTABLE_DEVICEMAP_IOMEMORY: u32 = 0x01 | 0x02 | 0x04;

struct ApertureState {
    address: u64,
    nbytes: usize,
    fd: i32,
    refs: usize,
}

fn aperture_lock() -> &'static Mutex<Option<ApertureState>> {
    static STATE: OnceLock<Mutex<Option<ApertureState>>> = OnceLock::new();
    STATE.get_or_init(|| Mutex::new(None))
}

#[cfg(unix)]
pub(super) unsafe fn acquire_aperture(
    driver: &Arc<Driver>,
    address: u64,
    nbytes: usize,
) -> Result<()> {
    let mut guard = aperture_lock().lock().unwrap_or_else(|e| e.into_inner());
    if let Some(state) = guard.as_mut() {
        if state.address != address || state.nbytes != nbytes {
            return Err(invalid(format!(
                "PCIe multicast aperture mismatch: active {:#x}+{}, requested {:#x}+{}",
                state.address, state.nbytes, address, nbytes
            )));
        }
        state.refs += 1;
        return Ok(());
    }

    let file = OpenOptions::new()
        .read(true)
        .write(true)
        .open("/dev/mem")
        .map_err(|e| invalid(format!("cannot open /dev/mem for PCIe multicast aperture: {e}")))?;
    let fd = file.as_raw_fd();
    let mapped = unsafe {
        libc::mmap(
            address as Handle,
            nbytes,
            libc::PROT_READ | libc::PROT_WRITE,
            libc::MAP_SHARED | libc::MAP_FIXED_NOREPLACE,
            fd,
            MCAST_HOLE_PHYS,
        )
    };
    if mapped != address as Handle {
        return Err(invalid(format!(
            "cannot mmap /dev/mem at {address:#x}: {}",
            std::io::Error::last_os_error()
        )));
    }
    let status = unsafe {
        (driver.host_register)(
            mapped,
            nbytes,
            CU_MEMHOSTREGISTER_PORTABLE_DEVICEMAP_IOMEMORY,
        )
    };
    if status != 0 {
        unsafe {
            libc::munmap(mapped, nbytes);
        }
        driver.check("cuMemHostRegister_v2(IOMEMORY)", status)?;
    }
    let raw_fd = std::os::unix::io::IntoRawFd::into_raw_fd(file);
    *guard = Some(ApertureState {
        address,
        nbytes,
        fd: raw_fd,
        refs: 1,
    });
    Ok(())
}

#[cfg(unix)]
pub(super) unsafe fn release_aperture(driver: &Arc<Driver>, address: u64, nbytes: usize) {
    let mut guard = aperture_lock().lock().unwrap_or_else(|e| e.into_inner());
    let Some(state) = guard.as_mut() else {
        return;
    };
    if state.address != address || state.nbytes != nbytes {
        return;
    }
    state.refs = state.refs.saturating_sub(1);
    if state.refs == 0 {
        let state = guard.take().unwrap();
        let _ = disable_switches();
        unsafe {
            (driver.host_unregister)(state.address as Handle);
            libc::munmap(state.address as Handle, state.nbytes);
            libc::close(state.fd);
        }
    }
}

fn device_bdf(driver: &Arc<Driver>, device: i32) -> Result<String> {
    let mut buf = [0u8; 32];
    unsafe {
        driver.check(
            "cuDeviceGetPCIBusId",
            (driver.device_pci_bus_id)(buf.as_mut_ptr().cast::<c_char>(), buf.len() as i32, device),
        )?;
    }
    let raw = unsafe { CStr::from_ptr(buf.as_ptr().cast::<c_char>()) }
        .to_string_lossy()
        .to_ascii_lowercase();
    if raw.len() == 12 {
        Ok(raw)
    } else if raw.len() > 12 {
        // cuDeviceGetPCIBusId can return 8-hex-digit domain (e.g. 00000000:09:00.0); normalize to 4 digits.
        let parts: Vec<&str> = raw.split(':').collect();
        if parts.len() == 3 {
            let dom = u32::from_str_radix(parts[0], 16)
                .map_err(|_| invalid(format!("unexpected PCI bus id {raw:?}")))?;
            Ok(format!("{dom:04x}:{}:{}", parts[1], parts[2]))
        } else {
            Ok(raw)
        }
    } else {
        Ok(raw)
    }
}

fn run_ctl(args: &[&str]) -> Result<String> {
    let is_root = unsafe { libc::geteuid() == 0 };
    let output = if is_root {
        Command::new(MCAST_CTL_BIN).args(args).output()
    } else {
        Command::new("sudo")
            .arg("-n")
            .arg(MCAST_CTL_BIN)
            .args(args)
            .output()
    }
    .map_err(|e| invalid(format!("cannot run {MCAST_CTL_BIN}: {e}")))?;
    if !output.status.success() {
        return Err(invalid(format!(
            "{MCAST_CTL_BIN} {:?} failed ({}): {}",
            args,
            output.status,
            String::from_utf8_lossy(&output.stderr).trim()
        )));
    }
    Ok(String::from_utf8_lossy(&output.stdout).trim().to_string())
}

/// Allocate a 128 MiB physically contiguous, 128 MiB-BAR1-aligned VMM handle mapped at
/// `address` (offset 0) and return `(bdf, aligned_bar1_phys)`.
pub(super) unsafe fn allocate_aligned_recv(
    driver: &Arc<Driver>,
    device: i32,
    address: u64,
    nbytes: usize,
) -> Result<(String, u64)> {
    if nbytes != MCAST_WINDOW_BYTES {
        return Err(invalid(format!(
            "{RECV_NAME} requires {MCAST_WINDOW_BYTES} bytes, got {nbytes}"
        )));
    }
    let bdf = device_bdf(driver, device)?;
    let properties = AllocationProperties {
        kind: 1,
        handles: 0,
        location: Location { kind: 1, device },
        windows: null_mut(),
        flags: [0; 8],
    };
    let access = Access {
        location: Location { kind: 1, device },
        flags: 3,
    };
    let size_mb = nbytes >> 20;
    let mut fillers: Vec<u64> = Vec::new();
    let mut prev_p0: Option<u64> = None;
    let result = (|| -> Result<u64> {
        for attempt in 0u64..12 {
            let mut physical = 0u64;
            unsafe {
                driver.check(
                    "cuMemCreate",
                    (driver.physical_create)(&mut physical, nbytes, &properties, 0),
                )?;
                let mapped = (driver.map)(address, nbytes, 0, physical, 0);
                if let Err(err) = driver.check("cuMemMap", mapped) {
                    (driver.physical_release)(physical);
                    return Err(err);
                }
                if let Err(err) =
                    driver.check("cuMemSetAccess", (driver.access)(address, nbytes, &access, 1))
                {
                    (driver.unmap)(address, nbytes);
                    (driver.physical_release)(physical);
                    return Err(err);
                }
            }
            let sentinel: u64 = 0x67B0_0000_0000_0000u64
                | ((device as u64 & 0xF) << 40)
                | ((attempt & 0xF) << 32);
            for chunk in 0..(size_mb / 2) {
                let value = sentinel | (chunk as u64);
                unsafe {
                    if let Err(err) = driver.check(
                        "cuMemcpyHtoD_v2",
                        (driver.upload)(
                            address + ((chunk as u64) << 21),
                            (&value as *const u64).cast::<c_void>(),
                            8,
                        ),
                    ) {
                        (driver.unmap)(address, nbytes);
                        (driver.physical_release)(physical);
                        return Err(err);
                    }
                }
            }
            unsafe {
                if let Err(err) = driver.check("cuCtxSynchronize", (driver.context_sync)()) {
                    (driver.unmap)(address, nbytes);
                    (driver.physical_release)(physical);
                    return Err(err);
                }
            }

            let sent_hex = format!("{sentinel:#x}");
            let size_s = size_mb.to_string();
            let out = match run_ctl(&[
                "scan",
                "--bdf",
                &bdf,
                "--sentinel",
                &sent_hex,
                "--size-mb",
                &size_s,
                "--scan-gb",
                "128",
            ]) {
                Ok(out) => out,
                Err(err) => {
                    unsafe {
                        (driver.unmap)(address, nbytes);
                        (driver.physical_release)(physical);
                    }
                    return Err(err);
                }
            };
            let parts: Vec<&str> = out.split_whitespace().collect();
            if parts.len() != 4 {
                unsafe {
                    (driver.unmap)(address, nbytes);
                    (driver.physical_release)(physical);
                }
                return Err(invalid(format!("unexpected pcie-mcast-ctl scan output: {out:?}")));
            }
            let p0 = u64::from_str_radix(parts[0].trim_start_matches("0x"), 16)
                .map_err(|_| invalid(format!("invalid BAR1 phys in scan output: {out:?}")))?;
            let contig = parts[1] == "1";
            let aligned = parts[2] == "1";
            let gap_up_mb: usize = parts[3]
                .parse()
                .map_err(|_| invalid(format!("invalid gap_mb in scan output: {out:?}")))?;
            let rem_mb: usize = ((p0 % (nbytes as u64)) >> 20) as usize;
            let gap_mb = if prev_p0.is_some_and(|prev| p0 < prev) {
                rem_mb
            } else {
                gap_up_mb
            };
            prev_p0 = Some(p0);
            if contig && aligned {
                unsafe {
                    (driver.physical_release)(physical);
                    driver.check("cuMemsetD8_v2", (driver.zero)(address, 0, nbytes))?;
                    driver.check("cuCtxSynchronize", (driver.context_sync)())?;
                }
                return Ok(p0);
            }
            unsafe {
                (driver.unmap)(address, nbytes);
            }
            // Keep unaligned handle pinned until success so the gap_mb filler steps strictly past it.
            fillers.push(physical);
            if gap_mb > 0 {
                let mut filler = 0u64;
                unsafe {
                    driver.check(
                        "cuMemCreate(filler)",
                        (driver.physical_create)(&mut filler, gap_mb << 20, &properties, 0),
                    )?;
                }
                fillers.push(filler);
            }
        }
        Err(invalid(format!(
            "cannot allocate 128 MiB-BAR1-aligned {RECV_NAME} on {bdf}"
        )))
    })();
    for filler in fillers {
        unsafe {
            (driver.physical_release)(filler);
        }
    }
    let bar1_phys = result?;
    Ok((bdf, bar1_phys))
}

pub(super) fn enable_switches(entries: &[(usize, String, u64)]) -> Result<()> {
    if entries.is_empty() {
        return Ok(());
    }
    if entries.len() != 9 {
        return Err(invalid(format!(
            "PEX88096 hardware multicast requires 9 ranks, got {}",
            entries.len()
        )));
    }
    let map = entries
        .iter()
        .map(|(r, bdf, phys)| format!("{r}:{bdf}:{phys:#x}"))
        .collect::<Vec<_>>()
        .join(",");
    let hole = format!("{MCAST_HOLE_PHYS:#x}");
    let gmb = MCAST_GROUP_MB.to_string();
    let ng = MCAST_NUM_GROUPS.to_string();
    run_ctl(&[
        "enable",
        "--window-phys",
        &hole,
        "--group-mb",
        &gmb,
        "--num-groups",
        &ng,
        "--map",
        &map,
    ])?;
    Ok(())
}

pub(super) fn disable_switches() -> Result<()> {
    run_ctl(&["disable"]).map(|_| ())
}
