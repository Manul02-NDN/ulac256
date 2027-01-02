# ULAC-256 (`libulac256`) — Нормативний `0-FP` 256-Канальний Кодек, `RAID-6 FEC` та `Q24 Polyphase ASRC`

[![Suite Release](https://img.shields.io/badge/LanVid_Suite-v6.5.1-0A84FF?style=flat-square&logo=github)](https://github.com/Manul02-NDN/lanvid/releases/latest)
[![ChronoOS Server](https://img.shields.io/badge/ChronoOS-v2.4.1-2EA043?style=flat-square)](https://github.com/Manul02-NDN/ChronoOS/releases/latest)
[![Normative 0-FP](https://img.shields.io/badge/Normative_Core-15%2F15_Objects_0_FP-success?style=flat-square)](scripts/check_no_fp.sh)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue?style=flat-square)](LICENSE)

> **English Summary:** **ULAC-256 (`libulac256`)** is a 100% sovereign open-source (`MIT`) deterministic integer-only (`15/15` objects verified `0 FP`) 256-channel broadcast audio codec, `RAID-6 / Cauchy` packet erasure engine, `0.50 ms` stage IEM framing (`24` samples @ `48 kHz`), `Q24` SIMD polyphase asynchronous sample-rate converter (`110+ dB THD+N`), zero-alloc RT audio HAL (`Hermite` WASAPI SRC + lock-free clock/burst telemetry), and `LAN MIDI2` transport (`rt_alloc == 0`). Built with an `SSE4.2 / SSSE3` baseline and runtime `CPUID + XGETBV` dispatch to `AVX2`, it powers **CrossLink Studio**, **BroadcastDAW v6.5.1**, and **ChronoOS v2.4.1**.

**ULAC-256 (`libulac256`)** — детермінований цілочисельний аудіокодек та мережевий AoIP-транспорт жорсткого реального часу до **256 каналів** (`48 / 96 кГц`, `16 / 24 біти`), який забезпечує звукове ядро комплексу **[LanVid & CrossLink Studio Suite v6.5.1](https://github.com/Manul02-NDN/lanvid/releases/latest)** і серверної ОС **[ChronoOS v2.4.1](https://github.com/Manul02-NDN/ChronoOS/releases/latest)**.

---

## Інженерні характеристики

- **`15 / 15` об'єктів із `0` інструкцій рухомої коми (`0 FP`):** цілочисельний LPC-предиктор, 4-потоковий `rANS4`, матриця прийому `ChronoRxMatrix`, `PI-PLL` та `Q24 Polyphase ASRC` дають ідентичний до останнього біта результат (`10/10` канонічних `SHA-256` у `test_bit_identity`) на `x86_64` та `ARM64`.
- **Побітово точний режим `L0` (`max_err == 0`) та каскадні рівні стиснення `L1..L3`:** автоматична адаптація смуги пропускання (`ABR`) зі збереженням фазової когерентності всіх 256 каналів.
- **Завадостійкість `RAID-6 / Cauchy FEC` + `SMPTE 2022-7` (`1+1`):** миттєве відновлення втрачених пакетів без додаткової буферизації повторів та нуль динамічних алокацій у RT-потоках (`rt_alloc == 0`).
- **Сумісність від `SSE4.2` до `AVX2` та `ARM64 NEON`:** ізольована одиниця трансляції `ulac_simd_avx2` викликається виключно після перевірки `CPUID + XGETBV (OSXSAVE)`, тому бібліотека безвідмовно працює на процесорах без `AVX2`.

---

## Збірка та верифікація `0 FP`

```bash
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel
ctest --test-dir build --output-on-failure
bash scripts/check_no_fp.sh build/CMakeFiles/ulac256.dir/src/*/*.o
```

## Ліцензія
100% **[MIT License](LICENSE)**.
