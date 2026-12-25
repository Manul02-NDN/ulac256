#!/usr/bin/env bash
# Static verification that ulac_dsp object files / archive contain ZERO
# floating-point instructions on ARM64 and x86_64.
set -euo pipefail

if [ "$#" -lt 1 ]; then
    echo "Usage: $0 <path-to-libulac_dsp.a-or-object-files...>" >&2
    exit 2
fi

OBJDUMP=""
if command -v llvm-objdump >/dev/null 2>&1; then
    OBJDUMP="llvm-objdump"
elif command -v objdump >/dev/null 2>&1; then
    OBJDUMP="objdump"
elif command -v xcrun >/dev/null 2>&1; then
    OBJDUMP="xcrun objdump"
else
    echo "ERROR: No objdump or llvm-objdump found in PATH." >&2
    exit 2
fi

# Regex matching ARM64 scalar/SIMD FP arithmetic/conversion/comparison mnemonics
# (excludes pure GPR<->NEON bit-transfer `fmov` used by integer SIMD auto-vectorization)
FP_ARM64_REGEX='[[:space:]](fadd|fsub|fmul|fdiv|fmadd|fmsub|fnmadd|fnmsub|fneg|fabs|fcmp|fcmpe|fccmp|fccmpe|fcsel|fcvt|fcvtas|fcvtau|fcvtms|fcvtmu|fcvtns|fcvtnu|fcvtps|fcvtpu|fcvtzs|fcvtzu|scvtf|ucvtf|fsqrt|frinta|frinti|frintm|frintn|frintp|frintx|frintz|fmax|fmaxnm|fmin|fminnm|fmla|fmls|frecpe|frsqrte)([[:space:]]|\.[0-9]|[[:cntrl:]]|$)'

# Regex matching x86_64 x87/SSE/AVX FP arithmetic/conversion/comparison mnemonics
# (excludes 128-bit register/memory moves like movaps/movups used by compiler memset/memcpy)
FP_X86_REGEX='[[:space:]](v?(add|sub|mul|div|sqrt|rsqrt|rcp|max|min|cmp|comi|ucomi|round|fmadd|fmsub|fnmadd|fnmsub)[0-9]*[sp][sd]|v?cvt[a-z0-9]*2[a-z0-9]*(ss|sd|ps|pd|si|pi)|fld[a-z0-9]*|fst[a-z0-9]*|fadd[a-z0-9]*|fsub[a-z0-9]*|fmul[a-z0-9]*|fdiv[a-z0-9]*|fcom[a-z0-9]*|fild|fist[a-z0-9]*)([[:space:]]|$)'

TOTAL_HITS=0

for target in "$@"; do
    if [ ! -e "$target" ]; then
        echo "ERROR: Target not found: $target" >&2
        exit 2
    fi

    DISASM=$($OBJDUMP -d "$target" 2>&1)

    # Filter out section headers, symbol labels, and comment lines; inspect instruction lines only.
    INSTR_LINES=$(printf '%s\n' "$DISASM" | grep -E '^[[:space:]]*[0-9a-fA-F]+:' || true)

    if [ -z "$INSTR_LINES" ]; then
        echo "ERROR: Disassembly produced 0 instructions for $target" >&2
        exit 2
    fi

    # Strip address and raw hex bytes to keep only mnemonic + operands
    HITS_ARM64=$(printf '%s\n' "$INSTR_LINES" | grep -E -i "$FP_ARM64_REGEX" || true)
    HITS_X86=$(printf '%s\n' "$INSTR_LINES" | grep -E -i "$FP_X86_REGEX" || true)

    if [ -n "$HITS_ARM64" ]; then
        echo "FAIL: ARM64 floating-point instructions detected in $target:" >&2
        printf '%s\n' "$HITS_ARM64" | head -n 40 >&2
        TOTAL_HITS=$((TOTAL_HITS + 1))
    fi

    if [ -n "$HITS_X86" ]; then
        echo "FAIL: x86_64 floating-point instructions detected in $target:" >&2
        printf '%s\n' "$HITS_X86" | head -n 40 >&2
        TOTAL_HITS=$((TOTAL_HITS + 1))
    fi
done

if [ "$TOTAL_HITS" -ne 0 ]; then
    echo "check_no_fp.sh: FAILED (floating-point instructions found)." >&2
    exit 1
fi

echo "check_no_fp.sh: PASSED (0 floating-point instructions in $*)."
exit 0
