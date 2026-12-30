"""Verify Meta UBM's 6.25 mm shortest spatial Fourier wavelength directly from official weights.

Requires: pip install "geo-brain-fm[ubm]"
"""

from __future__ import annotations

import math

import universal_brain as ub


def main() -> None:
    enc = ub.load_encoder("facebook/universal-brain-base", device="eeg").eval()
    pe = enc.model.tokenizers["eeg"].encoder_pos_embeds["space"]
    max_cycles_per_m = float(pe.coordinate_scale) * float(pe.frequencies.max().item())
    shortest_wavelength_mm = 1000.0 / max_cycles_per_m
    phase_per_cm_rad = 2.0 * math.pi * max_cycles_per_m * 0.01
    coherence_1cm = math.exp(-0.5 * phase_per_cm_rad**2)

    print(f"coordinate_scale:        {pe.coordinate_scale}")
    print(f"max frequency:           {pe.frequencies.max().item():.2f}")
    print(f"shortest wavelength:     {shortest_wavelength_mm:.2f} mm")
    print(f"phase wrap per 1 cm:     {math.degrees(phase_per_cm_rad):.1f} deg")
    print(f"expected coherence @1cm: {coherence_1cm:.3e}")


if __name__ == "__main__":
    main()
