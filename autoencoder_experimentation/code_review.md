# Explanation of the Functions in `glitch_frames/`

## `sage.data.noise.GlitchPopulation`

Generates a population of glitches based on the config file input to it. E.g. ``eucaif/v2/sage_analytic_glitches.yaml``.

**Usage:**

    pop = GlitchPopulation("eucaif/v2/sage_analytic_glitches.yaml")
    strain, events = pop.inject(strain, asd, generator=g) # strain: (D, T) or (B, D, T)

        Where
        B = Batch (number of segments)
        D = Detectors (each channel coincides with a detector)
        T = Time (number of samples in each segment)