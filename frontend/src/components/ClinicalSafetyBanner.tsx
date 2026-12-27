export function ClinicalSafetyBanner({ compact = false }: { compact?: boolean }) {
  return (
    <aside className="safety-layer-card" aria-label="Clinical Safety and Limitations">
      <div className="safety-header">
        <span className="safety-tag">Clinical Safety Layer</span>
        <strong>Important Clinical Governance &amp; Limitations Notice</strong>
      </div>
      <div className={compact ? "safety-grid-compact" : "safety-grid"}>
        <div>
          <div className="safety-item-title">AI Assistance Disclaimer</div>
          <p className="safety-item-copy">
            MammoSense is an academic research decision-support prototype and is not FDA-cleared or CE-marked for autonomous primary diagnosis.
          </p>
        </div>
        <div>
          <div className="safety-item-title">Human Verification Mandatory</div>
          <p className="safety-item-copy">
            Every probability, triage tier, Grad-CAM localization, and SHAP score must be verified by a certified radiologist, pathologist, or multidisciplinary tumor board.
          </p>
        </div>
        <div>
          <div className="safety-item-title">Model Limitations</div>
          <p className="safety-item-copy">
            Paired 5-fold multimodal fusion (`TCGA-BRCA`) covers `N = 122` cases with 2–4 overlapping exams (`OOF AUC = 0.529`); `Tier 3` uncertainty escalation triggers conservatively when inputs are borderline or noisy.
          </p>
        </div>
        <div>
          <div className="safety-item-title">Dataset &amp; Privacy Boundaries</div>
          <p className="safety-item-copy">
            Public screening cohorts (`CBIS-DDSM`, `BUSI`, `IDC`, `WBCD`, `GSE45827`) are never merged synthetically at the patient level, and raw patient images are excluded from persistent database storage.
          </p>
        </div>
      </div>
    </aside>
  );
}
