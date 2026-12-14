//! Online Roofline Switcher (`OffloadStream` vs `HostCompute`) with EMA & 3-step hysteresis.
//!
//! Pure-Rust mirror of `ayaka.scheduler.roofline` (`#![forbid(unsafe_code)]`).

/// Execution strategy for a host-resident weight segment.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ExecutionPath {
    /// Stream weights over PCIe to GPU and run GPU GEMM.
    OffloadStream,
    /// Copy compact activations to host RAM and execute on host CPU AMX/AVX-512.
    HostCompute,
}

/// Measured bandwidth and compute profile of a consumer workstation.
#[derive(Clone, Copy, Debug)]
pub struct HardwareProfile {
    pub pcie_h2d_gbps: f64,
    pub pcie_d2h_gbps: f64,
    pub host_ram_gbps: f64,
    pub host_cpu_tflops: f64,
    pub gpu_vram_gbps: f64,
    pub gpu_tflops: f64,
    pub dma_sync_overhead_ms: f64,
    pub cpu_dispatch_overhead_ms: f64,
}

impl Default for HardwareProfile {
    fn default() -> Self {
        Self {
            pcie_h2d_gbps: 24.0,
            pcie_d2h_gbps: 20.0,
            host_ram_gbps: 60.0,
            host_cpu_tflops: 1.5,
            gpu_vram_gbps: 500.0,
            gpu_tflops: 120.0,
            dma_sync_overhead_ms: 0.08,
            cpu_dispatch_overhead_ms: 0.12,
        }
    }
}

/// One spilled weight segment being routed.
#[derive(Clone, Copy, Debug)]
pub struct SpilledSegment {
    pub weight_bytes: u64,
    pub weight_elems: u64,
    pub activation_bytes_per_token: u64,
}

/// Routing decision with predicted wall times in milliseconds.
#[derive(Clone, Copy, Debug)]
pub struct RooflineDecision {
    pub path: ExecutionPath,
    pub offload_ms: f64,
    pub host_ms: f64,
    pub crossover_b: f64,
}

/// Crossover effective batch size `B*` above which PCIe streaming beats host CPU compute.
pub fn crossover_batch_size(
    hw: &HardwareProfile,
    weight_bytes: u64,
    weight_elems: u64,
) -> f64 {
    if weight_elems == 0 || hw.host_cpu_tflops <= 0.0 || hw.pcie_h2d_gbps <= 0.0 {
        return 1.0;
    }
    let bytes = weight_bytes as f64;
    let flops_per_tok = 2.0 * (weight_elems as f64);
    let offload_floor_s = bytes / (hw.pcie_h2d_gbps * 1e9);
    let cpu_compute_per_tok_s = flops_per_tok / (hw.host_cpu_tflops * 1e12);
    let cpu_bw_floor_s = if hw.host_ram_gbps > 0.0 {
        bytes / (hw.host_ram_gbps * 1e9)
    } else {
        0.0
    };
    if offload_floor_s <= cpu_bw_floor_s {
        return 1.0;
    }
    (offload_floor_s / cpu_compute_per_tok_s).max(1.0)
}

/// Online Roofline Switcher with EMA bandwidth/latency tracking and 3-step hysteresis.
#[derive(Clone, Debug)]
pub struct OnlineRooflineSwitcher {
    hw: HardwareProfile,
    ema_alpha: f64,
    hysteresis_steps: u32,
    current_path: ExecutionPath,
    pending_path: Option<ExecutionPath>,
    pending_streak: u32,
}

impl OnlineRooflineSwitcher {
    pub fn new(hw: HardwareProfile, ema_alpha: f64, hysteresis_steps: u32) -> Self {
        Self {
            hw,
            ema_alpha: ema_alpha.clamp(0.01, 1.0),
            hysteresis_steps: hysteresis_steps.max(1),
            current_path: ExecutionPath::OffloadStream,
            pending_path: None,
            pending_streak: 0,
        }
    }

    pub fn current_path(&self) -> ExecutionPath {
        self.current_path
    }

    pub fn observe_pcie_gbps(&mut self, measured_gbps: f64) {
        if measured_gbps > 0.0 && measured_gbps.is_finite() {
            self.hw.pcie_h2d_gbps =
                (1.0 - self.ema_alpha) * self.hw.pcie_h2d_gbps + self.ema_alpha * measured_gbps;
        }
    }

    pub fn decide(&mut self, seg: SpilledSegment, effective_batch: usize) -> RooflineDecision {
        let b = effective_batch.max(1) as f64;
        let bytes = seg.weight_bytes as f64;
        let flops = 2.0 * (seg.weight_elems as f64) * b;

        let pcie_ms = bytes / (self.hw.pcie_h2d_gbps * 1e6);
        let gpu_compute_ms = flops / (self.hw.gpu_tflops * 1e9);
        let offload_ms = pcie_ms.max(gpu_compute_ms) + self.hw.dma_sync_overhead_ms;

        let act_bytes = (seg.activation_bytes_per_token as f64) * b;
        let act_xfer_ms =
            act_bytes / (self.hw.pcie_d2h_gbps * 1e6) + act_bytes / (self.hw.pcie_h2d_gbps * 1e6);
        let host_bw_ms = bytes / (self.hw.host_ram_gbps * 1e6);
        let host_compute_ms = flops / (self.hw.host_cpu_tflops * 1e9);
        let host_ms = act_xfer_ms + host_bw_ms.max(host_compute_ms) + self.hw.cpu_dispatch_overhead_ms;

        let preferred = if host_ms < offload_ms {
            ExecutionPath::HostCompute
        } else {
            ExecutionPath::OffloadStream
        };

        if preferred == self.current_path {
            self.pending_path = None;
            self.pending_streak = 0;
        } else if self.pending_path == Some(preferred) {
            self.pending_streak += 1;
            if self.pending_streak >= self.hysteresis_steps {
                self.current_path = preferred;
                self.pending_path = None;
                self.pending_streak = 0;
            }
        } else {
            self.pending_path = Some(preferred);
            self.pending_streak = 1;
            if self.hysteresis_steps == 1 {
                self.current_path = preferred;
                self.pending_path = None;
                self.pending_streak = 0;
            }
        }

        RooflineDecision {
            path: self.current_path,
            offload_ms,
            host_ms,
            crossover_b: crossover_batch_size(&self.hw, seg.weight_bytes, seg.weight_elems),
        }
    }

    /// Speculative decoding guard on spilled MoE: avoid wide draft batches that multiply
    /// distinct active experts beyond the PCIe streaming crossover.
    pub fn should_speculate_on_moe(
        &self,
        expected_accepted_tokens: f64,
        unique_experts_plain: usize,
        unique_experts_verify: usize,
        spilled_fraction: f64,
    ) -> bool {
        if unique_experts_plain == 0 || unique_experts_verify == 0 {
            return true;
        }
        let expansion = (unique_experts_verify as f64) / (unique_experts_plain as f64);
        let effective_cost_ratio = 1.0 + spilled_fraction.clamp(0.0, 1.0) * (expansion - 1.0);
        expected_accepted_tokens > effective_cost_ratio * 1.05
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hysteresis_prevents_oscillation_and_switches_at_low_batch() {
        let hw = HardwareProfile {
            pcie_h2d_gbps: 16.0,
            host_ram_gbps: 80.0,
            host_cpu_tflops: 2.0,
            ..HardwareProfile::default()
        };
        let seg = SpilledSegment {
            weight_bytes: 256 * 1024 * 1024,
            weight_elems: 512 * 1024 * 1024,
            activation_bytes_per_token: 16 * 1024,
        };
        let mut sw = OnlineRooflineSwitcher::new(hw, 0.2, 3);
        // Step 1 & 2 stay on OffloadStream until 3-step hysteresis confirms HostCompute
        assert_eq!(sw.decide(seg, 1).path, ExecutionPath::OffloadStream);
        assert_eq!(sw.decide(seg, 1).path, ExecutionPath::OffloadStream);
        assert_eq!(sw.decide(seg, 1).path, ExecutionPath::HostCompute);
        // High batch switches back after 3 steps
        assert_eq!(sw.decide(seg, 128).path, ExecutionPath::HostCompute);
        assert_eq!(sw.decide(seg, 128).path, ExecutionPath::HostCompute);
        assert_eq!(sw.decide(seg, 128).path, ExecutionPath::OffloadStream);
    }

    #[test]
    fn moe_speculation_guard_blocks_expert_explosion() {
        let sw = OnlineRooflineSwitcher::new(HardwareProfile::default(), 0.2, 3);
        // 8 -> 32 unique experts (4x PCIe traffic) with only 2.0 expected accepted tokens -> deny
        assert!(!sw.should_speculate_on_moe(2.0, 8, 32, 0.9));
        // Resident MoE (spilled_fraction = 0.0) -> allow
        assert!(sw.should_speculate_on_moe(2.0, 8, 32, 0.0));
    }
}
