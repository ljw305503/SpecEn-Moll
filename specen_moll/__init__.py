"""SpecEn-Moll analysis pipeline (reference implementation).

Modules:
    features    : descriptor matrix + out-of-sample spectral embedding (Nystrom)
    specen      : SpecEn-Moll fusion network (PyTorch implementation)
    delong      : DeLong test for paired ROC AUC comparison
    cv_eval     : repeated stratified nested cross-validation
    scaffold_cv : Murcko-scaffold grouped cross-validation
    feature_ablation : textual / spectral / combined input ablation (SI Table S2)
    predict     : final fit and full screening prediction
"""
