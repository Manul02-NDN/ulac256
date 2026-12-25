#!/usr/bin/env bash
# ==============================================================================
# ULAC-256 / ChronoAudio — Bare-Metal Linux PREEMPT_RT Hub Setup & tc netem Lab
# Configures isolated RT CPUs, NIC IRQ pinning, socket buffers, and Wi-Fi storm
# emulation profiles via Linux `tc netem`.
# ==============================================================================
set -euo pipefail

IFACE="${1:-eth0}"
MODE="${2:-status}"

show_usage() {
    cat <<EOF
Usage: sudo $0 <interface> <mode>
Modes:
  rt-tune       Apply PREEMPT_RT sysctls, 16MB UDP buffers, NIC IRQ pinning & CPU governor
  netem-clean   Clear tc netem rules (clean Ethernet)
  netem-wifi    Emulate Wi-Fi Congestion (4% burst loss, 6ms jitter, 25% correlation)
  netem-storm   Emulate Severe Wi-Fi Storm (15% burst loss, 14ms jitter, 50% correlation)
  status        Show current NIC qdisc, CPU governor, and kernel RT status
EOF
}

case "$MODE" in
    rt-tune)
        echo "[ULAC-RT] Configuring kernel UDP buffers (>= 16 MB) & low-latency network..."
        sysctl -w net.core.rmem_max=16777216 net.core.wmem_max=16777216 \
                  net.core.rmem_default=4194304 net.core.wmem_default=4194304 \
                  net.core.netdev_max_backlog=10000 kernel.sched_rt_runtime_us=-1

        echo "[ULAC-RT] Setting CPU scaling governor to performance..."
        for g in /sys/devices/system/cpu/cpu*/cpufreq/scaling_governor; do
            [ -w "$g" ] && echo performance > "$g" || true
        done

        echo "[ULAC-RT] Pinning NIC ($IFACE) IRQs to CPU 1 (reserving CPUs 2-7 for isolcpus Audio/Hub)..."
        for irq in $(grep "$IFACE" /proc/interrupts | awk -F: '{print $1}' | tr -d ' '); do
            [ -w "/proc/irq/$irq/smp_affinity" ] && echo 2 > "/proc/irq/$irq/smp_affinity" || true
        done

        echo "[ULAC-RT] Recommended GRUB kernel cmdline for dedicated hub:"
        echo "  isolcpus=2-7 nohz_full=2-7 rcu_nocbs=2-7 threadirqs intel_idle.max_cstate=0"
        ;;
    netem-clean)
        tc qdisc del dev "$IFACE" root 2>/dev/null || true
        echo "[ULAC-NETEM] Cleared all tc netem rules on $IFACE."
        ;;
    netem-wifi)
        tc qdisc replace dev "$IFACE" root netem delay 3ms 6ms distribution normal loss 4% 25% reorder 2% 50%
        echo "[ULAC-NETEM] Active Wi-Fi Congestion profile on $IFACE (4% burst, 6ms jitter)."
        ;;
    netem-storm)
        tc qdisc replace dev "$IFACE" root netem delay 8ms 14ms distribution normal loss 15% 50% reorder 5% 50%
        echo "[ULAC-NETEM] Active Severe Storm profile on $IFACE (15% burst, 14ms jitter)."
        ;;
    status)
        uname -a
        tc qdisc show dev "$IFACE" 2>/dev/null || true
        ;;
    *)
        show_usage
        exit 1
        ;;
esac
