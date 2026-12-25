use std::fmt;

use serde::{Deserialize, Serialize};

use crate::telemetry::HardwareSnapshot;

pub const DEFAULT_KV_OVERHEAD_FACTOR: f64 = 1.15;
pub const FITS_MARGIN_RATIO: f64 = 0.85;
const BYTES_PER_GIB: f64 = 1024.0 * 1024.0 * 1024.0;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "SCREAMING_SNAKE_CASE")]
pub enum MemoryFitStatus {
    Fits,
    Tight,
    UnloadFirst,
    Loaded,
    Unknown,
}

impl fmt::Display for MemoryFitStatus {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let s = match self {
            Self::Fits => "FITS",
            Self::Tight => "TIGHT",
            Self::UnloadFirst => "UNLOAD FIRST",
            Self::Loaded => "LOADED",
            Self::Unknown => "",
        };
        f.write_str(s)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct MemoryHeadroom {
    pub available_gpu_pool_gb: f64,
    pub total_gpu_pool_gb: f64,
    pub system_available_gb: f64,
}

impl MemoryHeadroom {
    pub fn from_hardware(hw: &HardwareSnapshot) -> Self {
        let system_available_gb = hw.mem_available_bytes as f64 / BYTES_PER_GIB;
        if hw.vram_total_bytes > 0 || hw.gtt_total_bytes > 0 {
            let vram_free = hw.vram_total_bytes.saturating_sub(hw.vram_used_bytes);
            let gtt_free = hw.gtt_total_bytes.saturating_sub(hw.gtt_used_bytes);
            let gpu_pool_total = hw.vram_total_bytes.saturating_add(hw.gtt_total_bytes);
            let gpu_pool_free = vram_free.saturating_add(gtt_free);

            let is_uma = hw.mem_total_bytes > 0 && hw.gtt_total_bytes >= hw.mem_total_bytes / 4;
            let effective_free = if is_uma {
                gpu_pool_free.min(hw.mem_available_bytes.saturating_add(vram_free))
            } else {
                gpu_pool_free
            };

            Self {
                available_gpu_pool_gb: effective_free as f64 / BYTES_PER_GIB,
                total_gpu_pool_gb: gpu_pool_total as f64 / BYTES_PER_GIB,
                system_available_gb,
            }
        } else {
            Self {
                available_gpu_pool_gb: system_available_gb,
                total_gpu_pool_gb: hw.mem_total_bytes as f64 / BYTES_PER_GIB,
                system_available_gb,
            }
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct FitEvaluation {
    pub status: MemoryFitStatus,
    pub estimated_needed_gb: f64,
    pub available_headroom_gb: f64,
    pub kv_overhead_factor: f64,
}

pub fn evaluate_model_fit(
    size_gb: f64,
    is_loaded: bool,
    headroom: &MemoryHeadroom,
) -> FitEvaluation {
    if is_loaded {
        return FitEvaluation {
            status: MemoryFitStatus::Loaded,
            estimated_needed_gb: if size_gb > 0.0 {
                size_gb * DEFAULT_KV_OVERHEAD_FACTOR
            } else {
                0.0
            },
            available_headroom_gb: headroom.available_gpu_pool_gb,
            kv_overhead_factor: DEFAULT_KV_OVERHEAD_FACTOR,
        };
    }

    if size_gb <= 0.0 || !size_gb.is_finite() {
        return FitEvaluation {
            status: MemoryFitStatus::Unknown,
            estimated_needed_gb: 0.0,
            available_headroom_gb: headroom.available_gpu_pool_gb,
            kv_overhead_factor: DEFAULT_KV_OVERHEAD_FACTOR,
        };
    }

    let needed = size_gb * DEFAULT_KV_OVERHEAD_FACTOR;
    let status = if needed <= headroom.available_gpu_pool_gb * FITS_MARGIN_RATIO {
        MemoryFitStatus::Fits
    } else if needed <= headroom.available_gpu_pool_gb {
        MemoryFitStatus::Tight
    } else {
        MemoryFitStatus::UnloadFirst
    };

    FitEvaluation {
        status,
        estimated_needed_gb: needed,
        available_headroom_gb: headroom.available_gpu_pool_gb,
        kv_overhead_factor: DEFAULT_KV_OVERHEAD_FACTOR,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn gib(v: f64) -> u64 {
        (v * BYTES_PER_GIB) as u64
    }

    fn base_hw() -> HardwareSnapshot {
        HardwareSnapshot {
            ts_epoch: 0.0,
            cpu_busy_pct: 0.0,
            cpu_freq_mhz: None,
            load_1m: 0.0,
            load_5m: 0.0,
            load_15m: 0.0,
            mem_total_bytes: gib(54.7),
            mem_available_bytes: gib(46.0),
            mem_free_bytes: gib(20.0),
            mem_used_bytes: gib(8.7),
            cached_bytes: gib(26.0),
            buffers_bytes: 0,
            swap_total_bytes: gib(54.7),
            swap_used_bytes: 0,
            gpu_busy_pct: Some(2.0),
            vram_total_bytes: gib(8.0),
            vram_used_bytes: gib(1.0),
            gtt_total_bytes: gib(27.36),
            gtt_used_bytes: gib(0.12),
            sclk_mhz: None,
            gpu_power_w: None,
            vddgfx_mv: None,
            vddnb_mv: None,
            gpu_temp_c: None,
            cpu_temp_c: None,
            ram_temp_c: None,
            nvme_temp_c: None,
            ambient_temp_c: None,
            fans_rpm: Vec::new(),
            max_fan_rpm: None,
            disk_read_mb_s: 0.0,
            disk_write_mb_s: 0.0,
            net_rx_mb_s: 0.0,
            net_tx_mb_s: 0.0,
            zfs_arc: None,
            battery: None,
            sensors: Vec::new(),
        }
    }

    #[test]
    fn laptop_fit_thresholds() {
        let headroom = MemoryHeadroom::from_hardware(&base_hw());
        // Available GPU pool = 7 + 27.24 = 34.24 GiB (less than 46 + 7 = 53 GiB UMA cap)
        assert!((headroom.available_gpu_pool_gb - 34.24).abs() < 0.05);

        assert_eq!(
            evaluate_model_fit(9.0, false, &headroom).status,
            MemoryFitStatus::Fits
        );
        assert_eq!(
            evaluate_model_fit(27.0, false, &headroom).status,
            MemoryFitStatus::Tight
        );
        assert_eq!(
            evaluate_model_fit(36.5, false, &headroom).status,
            MemoryFitStatus::UnloadFirst
        );
        assert_eq!(
            evaluate_model_fit(36.5, true, &headroom).status,
            MemoryFitStatus::Loaded
        );
        assert_eq!(
            evaluate_model_fit(0.0, false, &headroom).status,
            MemoryFitStatus::Unknown
        );
    }

    #[test]
    fn uma_caps_headroom_by_os_available_ram() {
        let mut hw = base_hw();
        hw.mem_total_bytes = gib(117.7);
        hw.mem_available_bytes = gib(30.0); // e.g. ZFS + other procs consumed memory
        hw.vram_total_bytes = gib(8.0);
        hw.vram_used_bytes = gib(1.0);
        hw.gtt_total_bytes = gib(112.0);
        hw.gtt_used_bytes = gib(0.25);

        let headroom = MemoryHeadroom::from_hardware(&hw);
        // Capped at mem_available (30) + vram_free (7) = 37 GiB rather than gtt_free + vram_free (118.75)
        assert!((headroom.available_gpu_pool_gb - 37.0).abs() < 0.05);
        assert_eq!(
            evaluate_model_fit(60.5, false, &headroom).status,
            MemoryFitStatus::UnloadFirst
        );
    }

    #[test]
    fn cpu_only_fallback_uses_system_ram() {
        let mut hw = base_hw();
        hw.vram_total_bytes = 0;
        hw.vram_used_bytes = 0;
        hw.gtt_total_bytes = 0;
        hw.gtt_used_bytes = 0;
        hw.mem_total_bytes = gib(64.0);
        hw.mem_available_bytes = gib(40.0);

        let headroom = MemoryHeadroom::from_hardware(&hw);
        assert!((headroom.available_gpu_pool_gb - 40.0).abs() < 0.05);
        assert!((headroom.total_gpu_pool_gb - 64.0).abs() < 0.05);
        assert_eq!(
            evaluate_model_fit(20.0, false, &headroom).status,
            MemoryFitStatus::Fits
        );
    }
}
