# SPE-237488-PA | Proppant conductivity analysis

Mansoor Zoveidavianpoor and Ali Farokhi Nejad  
Shape- and Coating-Dependent Mechanical Response and Pack-Scale Conductivity of Coconut-Shell-Derived Ultralightweight Composite Proppants

Keep both scripts in the same writable folder. Use a fresh Python environment. Run from that folder.

    python -m pip install -r requirements.txt
    python pipeline_rev2.py
    python final_full_analysis_rev2.py

The scripts retain the historical output directory name pipeline_rev1_out. A rerun overwrites results. The pipeline generates stress, concentration, ensemble, Reynolds number and throat-narrowing diagnostics. The second script produces final_summary_both_materials.csv (Table 2) and a comparison plot (Fig. S-12). For Fig. 4a use ratio_sim_mean and ratio_sim_sd in stage5b_stress_ensemble.csv (seven packings). The quick-look pipeline_summary.png uses a single packing in its first panel. These scripts cover the conductivity calculations only. They do not reproduce the Abaqus simulations or laboratory tests.

## Input provenance

The stage0_load_data function embeds digitised conductivity series from Zoveidavianpoor et al. (2018), Fig. 9, https://doi.org/10.1016/j.petrol.2018.06.030 and Zoveidavianpoor and Gharibi (2016), Fig. 10, https://doi.org/10.1016/j.jngse.2016.10.045. The second series is uncoated coconut shell, not commercial ULW-1.25.

At 6,000 psi the digitised coated input is 1,850 md·ft. The published Table 3 benchmark is 1,881 md·ft. The model retains the digitised input to reproduce the analysis. The script headers and run instructions have been updated. One annotation describing that difference has been corrected to 1.65%. No calculation or data value was changed.

Python 3.12.16 and the dependency versions below were used for the proof checks. Random seeds are set in the code. Numerical results can vary slightly across systems.
