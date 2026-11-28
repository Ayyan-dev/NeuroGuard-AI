import {
  Activity,
  ArrowLeft,
  Brain,
  CheckCircle2,
  CircleAlert,
  Dna,
  FileText,
  HeartPulse,
  ScanLine,
  ShieldCheck,
  Sparkles,
} from "lucide-react";

const API_BASE = "http://127.0.0.1:8000";

function AnalysisResults({
  apiResult,
  onBack,
  onDashboard,
}) {
  const result = apiResult?.result || {};
  const fullReport = apiResult?.full_report || {};

  const patientId =
    apiResult?.patient_id || "Unknown patient";

  const finalPrediction =
    result.final_prediction || "N/A";

  const finalConfidence =
    result.final_confidence ?? 0;

  const decisionPolicy =
    result.decision_policy || "N/A";

  const reviewRequired =
    result.review_required ?? false;

  const decisionReason =
    result.decision_reason ||
    fullReport?.decision_agent?.reason ||
    "Decision explanation is not available.";

  const mriPrediction =
    result.mri?.prediction || "N/A";

  const mriConfidence =
    result.mri?.confidence ?? 0;

  const clinicalPrediction =
    result.clinical?.prediction || "N/A";

  const clinicalConfidence =
    result.clinical?.confidence ?? 0;

  const risk = result.risk || {};
  const nlp = result.nlp || {};
  const xai = result.xai || {};
  const gradcam = result.gradcam || {};
  const rag = result.rag || {};

  const riskLevel =
    risk.level || "N/A";

  const nlpLevel =
    nlp.level || "N/A";

  const agreement =
    mriPrediction === clinicalPrediction;

  const mriXai =
    xai?.mri_explanation || {};

  const clinicalXai =
    xai?.clinical_explanation || {};

  const mriFeatureEffects =
    mriXai?.top_feature_effects || [];

  const clinicalFeatureEffects =
    clinicalXai?.top_feature_effects || [];

  const combinedExplanation =
    xai?.combined_explanation ||
    "Combined NeuroGuard explanation is not available.";

  const gradcamResult =
    gradcam?.result || {};

  const gradcamPrediction =
    gradcamResult?.prediction || {};

  const gradcamUrls =
    gradcam?.image_urls || {};

  const ragEvidence =
    rag?.retrieved_evidence || [];

  const clinicalInput =
    result.clinical?.input_features ||
    fullReport?.clinical_agent?.input_features ||
    {};

  const apiMetadata =
    fullReport?.api_metadata || {};

  const additionalFields =
    apiMetadata?.additional_ui_fields || {};

  const riskFlags =
    risk?.flags || [];

  const nlpCategories =
    nlp?.positive_categories || [];

  return (
    <div className="nr-page">
      <style>{`
        @import url('https://fonts.googleapis.com/css2?family=Fraunces:opsz,wght@9..144,500;9..144,600&family=DM+Sans:wght@400;500;600;700&family=DM+Mono:wght@400;500&display=swap');
        .nr-page {
          --bg: #F3F6F0;
          --surface: #FFFFFF;
          --surface-soft: #EDF2E9;
          --border: #D5DFCF;
          --ink: #1E2A1B;
          --ink-soft: #53624E;
          --ink-faint: #8A9985;
          --brand: #79966F;
          --brand-soft: #DFE8D9;
          --deep: #27371F;
          --support: #E8F0E3;
          --support-text: #4D6A44;
          --oppose: #F6E9D6;
          --oppose-text: #9A6420;

          min-height: 100vh;
          padding: 28px clamp(16px, 4vw, 48px) 64px;
          background: var(--bg);
          color: var(--ink);
          font-family: 'DM Sans', system-ui, sans-serif;
          box-sizing: border-box;
        }

        .nr-page * {
          box-sizing: border-box;
        }

        .nr-page h1,
        .nr-page h2,
        .nr-page h3 {
          font-family: 'Fraunces', Georgia, serif;
          margin: 0;
        }

        .nr-topbar {
          display: flex;
          align-items: center;
          justify-content: space-between;
          gap: 18px;
          padding-bottom: 28px;
          border-bottom: 1px solid var(--border);
          margin-bottom: 30px;
          flex-wrap: wrap;
        }

        .nr-brand {
          display: flex;
          align-items: center;
          gap: 10px;
        }

        .nr-brand-mark {
          width: 34px;
          height: 34px;
          border-radius: 9px;
          display: flex;
          align-items: center;
          justify-content: center;
          background: var(--brand);
          color: white;
        }

        .nr-brand-name {
          font-family: 'Fraunces', Georgia, serif;
          font-weight: 600;
          font-size: 16px;
        }

        .nr-brand-sub {
          margin-top: 2px;
          font-size: 11px;
          color: var(--ink-faint);
          letter-spacing: .06em;
          font-family: 'DM Mono', monospace;
        }

        .nr-top-actions {
          display: flex;
          gap: 9px;
        }

        .nr-outline-button,
        .nr-dark-button {
          border-radius: 10px;
          padding: 10px 14px;
          font-size: 12.5px;
          font-weight: 600;
          cursor: pointer;
          display: inline-flex;
          align-items: center;
          gap: 7px;
        }

        .nr-outline-button {
          border: 1px solid var(--border);
          background: white;
          color: var(--ink-soft);
        }

        .nr-dark-button {
          border: none;
          background: var(--deep);
          color: white;
        }

        .nr-hero {
          background: var(--deep);
          border-radius: 18px;
          padding: 30px 32px;
          margin-bottom: 18px;
          color: white;
          display: grid;
          grid-template-columns: minmax(0, 1fr) auto;
          gap: 30px;
          align-items: center;
        }

        .nr-eyebrow {
          display: inline-flex;
          align-items: center;
          gap: 6px;
          padding: 5px 11px;
          border-radius: 100px;
          background: rgba(255,255,255,.08);
          color: #DDE8D7;
          font-size: 11px;
          font-weight: 600;
          letter-spacing: .08em;
          margin-bottom: 14px;
        }

        .nr-hero h1 {
          font-size: clamp(26px, 3.3vw, 35px);
          font-weight: 600;
        }

        .nr-hero h1 span {
          color: #DFE8D9;
        }

        .nr-hero p {
          color: #C3D1BC;
          margin: 9px 0 0;
          font-size: 14px;
          line-height: 1.6;
          max-width: 700px;
        }

        .nr-result-main {
          min-width: 210px;
          border: 1px solid rgba(255,255,255,.12);
          background: rgba(255,255,255,.06);
          border-radius: 14px;
          padding: 18px 20px;
        }

        .nr-result-main > span {
          display: block;
          color: #C3D1BC;
          font-size: 10px;
          letter-spacing: .08em;
          margin-bottom: 7px;
        }

        .nr-result-line {
          display: flex;
          align-items: baseline;
          gap: 12px;
        }

        .nr-result-line strong {
          font-family: 'Fraunces', Georgia, serif;
          font-size: 34px;
          color: #DFE8D9;
        }

        .nr-result-line b {
          font-family: 'DM Mono', monospace;
          font-size: 14px;
        }

        .nr-api-notice {
          display: flex;
          align-items: center;
          gap: 9px;
          padding: 11px 14px;
          background: white;
          border: 1px solid var(--border);
          border-radius: 11px;
          margin-bottom: 18px;
          color: var(--ink-soft);
          font-size: 12px;
        }

        .nr-api-notice svg {
          color: var(--brand);
          flex-shrink: 0;
        }

        .nr-summary-grid {
          display: grid;
          grid-template-columns: repeat(4, 1fr);
          gap: 14px;
          margin-bottom: 18px;
        }

        .nr-card {
          background: white;
          border: 1px solid var(--border);
          border-radius: 16px;
        }

        .nr-summary-card {
          padding: 17px 18px;
        }

        .nr-summary-icon {
          width: 35px;
          height: 35px;
          border-radius: 9px;
          background: var(--brand-soft);
          color: var(--brand);
          display: flex;
          align-items: center;
          justify-content: center;
          margin-bottom: 13px;
        }

        .nr-summary-card span {
          display: block;
          color: var(--ink-faint);
          font-size: 10.5px;
          text-transform: uppercase;
          letter-spacing: .06em;
          margin-bottom: 5px;
        }

        .nr-summary-card strong {
          font-size: 14px;
          overflow-wrap: anywhere;
        }

        .nr-decision {
          margin-bottom: 16px;
          background: var(--deep);
          border-radius: 16px;
          padding: 23px;
          color: white;
          display: flex;
          justify-content: space-between;
          align-items: center;
          gap: 20px;
        }

        .nr-decision-left {
          display: flex;
          align-items: flex-start;
          gap: 13px;
        }

        .nr-decision-icon {
          width: 41px;
          height: 41px;
          border-radius: 11px;
          display: flex;
          align-items: center;
          justify-content: center;
          background: rgba(124,147,240,.16);
          color: #DFE8D9;
          flex-shrink: 0;
        }

        .nr-kicker {
          margin: 0 0 5px;
          font-size: 10px;
          color: var(--ink-faint);
          text-transform: uppercase;
          letter-spacing: .09em;
          font-weight: 600;
        }

        .nr-decision .nr-kicker {
          color: #C3D1BC;
        }

        .nr-decision h2 {
          font-size: 17px;
          margin-bottom: 6px;
        }

        .nr-decision p {
          margin: 0;
          color: #C3D1BC;
          font-size: 12.5px;
          line-height: 1.55;
        }

        .nr-agreement {
          background: rgba(255,255,255,.08);
          border: 1px solid rgba(255,255,255,.1);
          padding: 10px 13px;
          border-radius: 10px;
          flex-shrink: 0;
        }

        .nr-agreement span {
          display: block;
          color: #C3D1BC;
          font-size: 9px;
          letter-spacing: .08em;
          margin-bottom: 4px;
        }

        .nr-agreement strong {
          color: #DFE8D9;
          font-size: 12px;
        }

        .nr-main-grid {
          display: grid;
          grid-template-columns: 1.55fr 1fr;
          gap: 16px;
          margin-bottom: 16px;
          align-items: start;
        }

        .nr-panel {
          padding: 21px 22px;
        }

        .nr-panel-heading {
          padding-bottom: 17px;
          border-bottom: 1px solid var(--border);
          margin-bottom: 18px;
        }

        .nr-panel h2 {
          font-size: 17px;
        }

        .nr-agent-grid {
          display: grid;
          grid-template-columns: repeat(2, 1fr);
          gap: 12px;
        }

        .nr-agent {
          border: 1px solid var(--border);
          border-radius: 12px;
          padding: 16px;
        }

        .nr-agent-top {
          display: flex;
          justify-content: space-between;
          align-items: center;
          gap: 10px;
          margin-bottom: 17px;
        }

        .nr-agent-name {
          display: flex;
          align-items: center;
          gap: 9px;
        }

        .nr-agent-icon {
          width: 31px;
          height: 31px;
          border-radius: 8px;
          background: var(--surface-soft);
          display: flex;
          align-items: center;
          justify-content: center;
          color: var(--ink-soft);
        }

        .nr-agent-name strong {
          font-size: 12.5px;
        }

        .nr-online {
          display: flex;
          align-items: center;
          gap: 5px;
          color: #5E7A55;
          font-size: 10px;
          font-weight: 600;
        }

        .nr-online span {
          width: 5px;
          height: 5px;
          border-radius: 50%;
          background: #5E7A55;
        }

        .nr-prediction {
          display: flex;
          justify-content: space-between;
          align-items: flex-end;
          gap: 10px;
        }

        .nr-prediction span {
          display: block;
          font-size: 10px;
          color: var(--ink-faint);
          text-transform: uppercase;
          letter-spacing: .05em;
          margin-bottom: 4px;
        }

        .nr-prediction strong {
          color: var(--brand);
          font-family: 'DM Mono', monospace;
          font-size: 19px;
        }

        .nr-confidence {
          text-align: right;
        }

        .nr-confidence b {
          font-family: 'DM Mono', monospace;
          font-size: 14px;
        }

        .nr-confidence-track {
          height: 5px;
          background: var(--surface-soft);
          border-radius: 100px;
          margin-top: 7px;
          width: 100px;
          overflow: hidden;
        }

        .nr-confidence-fill {
          height: 100%;
          background: var(--brand);
          border-radius: 100px;
        }

        .nr-support-card {
          border: 1px solid var(--border);
          border-radius: 12px;
          padding: 15px;
          margin-bottom: 11px;
        }

        .nr-support-card:last-child {
          margin-bottom: 0;
        }

        .nr-support-head {
          display: flex;
          justify-content: space-between;
          gap: 10px;
          margin-bottom: 8px;
        }

        .nr-support-name {
          display: flex;
          align-items: center;
          gap: 8px;
          font-size: 12.5px;
          font-weight: 600;
        }

        .nr-level {
          padding: 4px 9px;
          border-radius: 100px;
          background: var(--brand-soft);
          color: var(--brand);
          font-family: 'DM Mono', monospace;
          font-size: 10px;
          font-weight: 700;
        }

        .nr-support-card p {
          margin: 0;
          color: var(--ink-soft);
          font-size: 12.5px;
          line-height: 1.6;
        }

        .nr-tags {
          display: flex;
          flex-wrap: wrap;
          gap: 6px;
          margin-top: 10px;
        }

        .nr-tag {
          border-radius: 100px;
          background: #EDF2E9;
          color: var(--ink-soft);
          padding: 5px 9px;
          font-size: 9.5px;
          font-family: 'DM Mono', monospace;
        }

        .nr-xai-grid {
          display: grid;
          grid-template-columns: 1fr 1fr;
          gap: 16px;
        }

        .nr-xai-block {
          border: 1px solid var(--border);
          border-radius: 12px;
          overflow: hidden;
        }

        .nr-xai-title {
          padding: 14px 15px;
          background: #F8FAF6;
          border-bottom: 1px solid var(--border);
        }

        .nr-xai-title strong {
          display: block;
          font-size: 13px;
        }

        .nr-xai-title span {
          font-size: 11px;
          color: var(--ink-faint);
        }

        .nr-feature-row {
          padding: 12px 14px;
          border-bottom: 1px solid #E6EDE0;
        }

        .nr-feature-row:last-child {
          border-bottom: none;
        }

        .nr-feature-top {
          display: flex;
          justify-content: space-between;
          gap: 10px;
          margin-bottom: 5px;
        }

        .nr-feature-name {
          font-size: 12px;
          font-weight: 600;
        }

        .nr-effect {
          font-size: 9.5px;
          padding: 4px 7px;
          border-radius: 100px;
          font-weight: 700;
          white-space: nowrap;
        }

        .nr-effect.supports {
          background: var(--support);
          color: var(--support-text);
        }

        .nr-effect.opposes {
          background: var(--oppose);
          color: var(--oppose-text);
        }

        .nr-effect.neutral {
          background: #EDF2E9;
          color: var(--ink-soft);
        }

        .nr-feature-meta {
          display: flex;
          flex-wrap: wrap;
          gap: 12px;
          color: var(--ink-faint);
          font-size: 10.5px;
        }

        .nr-gradcam-grid {
          display: grid;
          grid-template-columns: repeat(3, 1fr);
          gap: 10px;
          margin-bottom: 13px;
        }

        .nr-gradcam-image {
          border: 1px solid var(--border);
          border-radius: 10px;
          overflow: hidden;
          background: #F8FAF6;
        }

        .nr-gradcam-image img {
          display: block;
          width: 100%;
          height: 210px;
          object-fit: cover;
        }

        .nr-gradcam-image span {
          display: block;
          text-align: center;
          padding: 8px;
          color: var(--ink-soft);
          font-size: 10.5px;
          font-weight: 600;
        }

        .nr-warning-box {
          border-radius: 10px;
          background: #F6F1E6;
          padding: 11px 12px;
          color: #756644;
          font-size: 10.5px;
          line-height: 1.55;
        }

        .nr-rag-item {
          border: 1px solid var(--border);
          border-radius: 11px;
          padding: 13px 14px;
          margin-bottom: 10px;
        }

        .nr-rag-item:last-child {
          margin-bottom: 0;
        }

        .nr-rag-rank {
          font-size: 9px;
          color: var(--brand);
          font-family: 'DM Mono', monospace;
          font-weight: 700;
          margin-bottom: 4px;
        }

        .nr-rag-item h3 {
          font-size: 12.5px;
          line-height: 1.4;
          margin-bottom: 6px;
        }

        .nr-rag-meta {
          color: var(--ink-faint);
          font-size: 10px;
          margin-bottom: 7px;
        }

        .nr-rag-item p {
          margin: 0;
          color: var(--ink-soft);
          font-size: 11.5px;
          line-height: 1.6;
        }

        .nr-final-explanation {
          border-radius: 12px;
          padding: 18px;
          background: #F8FAF6;
          border: 1px solid var(--border);
          color: var(--ink-soft);
          font-size: 13px;
          line-height: 1.75;
        }

        .nr-disclaimer {
          display: flex;
          gap: 10px;
          align-items: flex-start;
          padding: 15px 16px;
          margin-top: 16px;
          background: #EDF2E9;
          border-radius: 11px;
          color: var(--ink-soft);
          font-size: 11.5px;
          line-height: 1.55;
        }

        .nr-disclaimer svg {
          color: var(--brand);
          flex-shrink: 0;
          margin-top: 1px;
        }

        .nr-input-data {
          display: grid;
          grid-template-columns: repeat(3, 1fr);
          gap: 10px;
        }

        .nr-input-item {
          padding: 12px 13px;
          border: 1px solid var(--border);
          border-radius: 10px;
          background: #F8FAF6;
        }

        .nr-input-item span {
          display: block;
          font-size: 9.5px;
          text-transform: uppercase;
          letter-spacing: .06em;
          color: var(--ink-faint);
          margin-bottom: 5px;
        }

        .nr-input-item strong {
          font-size: 12.5px;
        }

        @media (max-width: 1100px) {
          .nr-summary-grid {
            grid-template-columns: repeat(2, 1fr);
          }

          .nr-main-grid,
          .nr-xai-grid {
            grid-template-columns: 1fr;
          }

          .nr-input-data {
            grid-template-columns: repeat(2, 1fr);
          }

          .nr-gradcam-grid {
            grid-template-columns: 1fr;
          }

          .nr-gradcam-image img {
            height: auto;
          }
        }

        @media (max-width: 720px) {
          .nr-page {
            padding: 20px 14px 40px;
          }

          .nr-hero {
            grid-template-columns: 1fr;
          }

          .nr-result-main {
            min-width: 0;
          }

          .nr-summary-grid,
          .nr-agent-grid,
          .nr-input-data {
            grid-template-columns: 1fr;
          }

          .nr-decision {
            flex-direction: column;
            align-items: flex-start;
          }
        }


        /* NeuroGuard dashboard visual system — presentation only. */
        .nr-page {
          position: relative;
          isolation: isolate;
          overflow: hidden;
          --sage: #79966F;
          --sage-dark: #5E7A55;
        }
        .nr-page::before {
          content: "";
          position: absolute;
          z-index: -1;
          top: -180px;
          right: -170px;
          width: 540px;
          height: 540px;
          pointer-events: none;
          border-radius: 50%;
          background: radial-gradient(circle, #DFE8D9 0%, rgba(223,232,217,0) 69%);
          animation: nrDrift 18s ease-in-out infinite alternate;
        }
        .nr-page button { font-family: 'DM Sans', system-ui, sans-serif; }
        .nr-page h1, .nr-page h2, .nr-page h3 {
          font-family: 'Fraunces', Georgia, serif;
          font-weight: 600;
          letter-spacing: -.012em;
        }
        .nr-page :focus-visible { outline: 2px solid var(--sage); outline-offset: 3px; }
        @keyframes nrRise { from { opacity: 0; transform: translateY(17px); } to { opacity: 1; transform: translateY(0); } }
        @keyframes nrDrift { to { transform: translate(-60px,48px) scale(1.12); } }
        @keyframes nrPulse { 0% { box-shadow: 0 0 0 0 rgba(121,150,111,.4); } 100% { box-shadow: 0 0 0 10px rgba(121,150,111,0); } }
        @keyframes nrShine { to { transform: translateX(275%) skewX(-20deg); } }
        @keyframes nrGrow { from { transform: scaleX(0); } to { transform: scaleX(1); } }
        .nr-topbar {
          position: relative;
          padding: 6px 0 22px;
          margin-bottom: 26px;
          animation: nrRise .55s both;
        }
        .nr-brand { gap: 11px; }
        .nr-brand-mark {
          width: 38px; height: 38px; border-radius: 11px;
          background: var(--sage);
          animation: nrPulse 2.8s infinite;
        }
        .nr-brand-name { font-family: 'Fraunces', Georgia, serif; font-size: 18px; }
        .nr-brand-sub { font-family: 'DM Sans',system-ui,sans-serif; font-size: 12px; letter-spacing: 0; }
        .nr-outline-button, .nr-dark-button {
          border-radius: 11px;
          padding: 11px 15px;
          font-family: 'DM Sans',system-ui,sans-serif;
          transition: background .2s, color .2s, border-color .2s, transform .2s, box-shadow .2s;
        }
        .nr-outline-button:hover {
          background: var(--surface-soft);
          border-color: var(--sage);
          color: var(--deep);
          transform: translateY(-2px);
        }
        .nr-dark-button:hover {
          background: var(--sage-dark);
          box-shadow: 0 8px 18px rgba(39,55,31,.18);
          transform: translateY(-2px);
        }
        .nr-hero {
          position: relative;
          isolation: isolate;
          overflow: hidden;
          border-radius: 22px;
          padding: 34px 36px;
          margin-bottom: 22px;
          background: linear-gradient(135deg,#27371F 0%,#3A5030 60%,#4B6640 100%);
          animation: nrRise .65s .08s both;
        }
        .nr-hero > * { position: relative; z-index: 1; }
        .nr-hero::before, .nr-hero::after {
          content: "";
          position: absolute;
          z-index: 0;
          border: 1px dashed rgba(223,232,217,.3);
          border-radius: 50%;
          pointer-events: none;
        }
        .nr-hero::before { width: 340px; height: 340px; right: -85px; top: -160px; }
        .nr-hero::after { width: 210px; height: 210px; right: 52px; top: -90px; border-style: solid; border-color: rgba(223,232,217,.16); }
        .nr-eyebrow {
          padding: 6px 12px;
          font-size: 11.5px;
          font-family: 'DM Sans',system-ui,sans-serif;
          letter-spacing: .025em;
          background: rgba(223,232,217,.12);
          color: #DFE8D9;
        }
        .nr-hero h1 { font-size: clamp(29px,3.6vw,40px); }
        .nr-hero h1 span { color: #DFE8D9; font-style: italic; }
        .nr-hero p { color: #C3D1BC; font-size: 14px; }
        .nr-result-main {
          border-radius: 15px;
          background: rgba(223,232,217,.12);
          border-color: rgba(223,232,217,.2);
          padding: 20px 22px;
          backdrop-filter: blur(4px);
        }
        .nr-result-main > span { color: #C3D1BC; font-size: 11px; }
        .nr-result-line strong { color: #DFE8D9; font-size: 38px; }
        .nr-result-line b { color: #fff; }
        .nr-api-notice {
          border-radius: 12px;
          padding: 13px 16px;
          color: var(--ink-soft);
          animation: nrRise .6s .2s both;
        }
        .nr-api-notice svg { color: var(--sage-dark); }
        .nr-summary-grid { gap: 16px; margin-bottom: 20px; }
        .nr-card {
          background: var(--surface);
          border: 1px solid var(--border);
          border-radius: 18px;
          transition: border-color .25s, transform .25s, box-shadow .25s;
        }
        .nr-summary-card {
          position: relative;
          overflow: hidden;
          padding: 20px;
          min-height: 137px;
          animation: nrRise .65s .24s both;
        }
        .nr-summary-card::before {
          content: ""; position: absolute; top: 0; left: 0;
          height: 3px; width: 100%;
          background: var(--sage);
          transform: scaleX(0); transform-origin: left;
          transition: transform .3s;
        }
        .nr-summary-card:hover {
          transform: translateY(-4px);
          border-color: var(--sage);
          box-shadow: 0 13px 26px rgba(94,122,85,.15);
        }
        .nr-summary-card:hover::before { transform: scaleX(1); }
        .nr-summary-icon {
          width: 42px; height: 42px; border-radius: 12px;
          color: #fff; background: var(--sage);
        }
        .nr-summary-card span {
          font-family: 'DM Sans',system-ui,sans-serif;
          color: var(--ink-soft);
          text-transform: none;
          letter-spacing: 0;
          font-size: 12.5px;
          margin-bottom: 7px;
        }
        .nr-summary-card strong { font-size: 16px; font-weight: 700; color: var(--ink); }
        .nr-decision {
          position: relative;
          overflow: hidden;
          isolation: isolate;
          border-radius: 18px;
          background: linear-gradient(140deg,#27371F 0%,#3A5030 100%);
          padding: 24px 26px;
          animation: nrRise .65s .3s both;
        }
        .nr-decision::before { content: ""; position: absolute; width: 180px; height: 180px; border-radius: 50%; border: 1px solid rgba(223,232,217,.16); right: -40px; bottom: -115px; z-index: 0; pointer-events: none; }
        .nr-decision > * { position: relative; z-index: 1; }
        .nr-decision-icon {
          width: 44px; height: 44px; border-radius: 12px;
          background: rgba(223,232,217,.16);
          color: #DFE8D9;
        }
        .nr-decision h2 { font-size: 21px; }
        .nr-decision p { color: #C3D1BC; font-size: 13px; }
        .nr-decision .nr-kicker { color: #C3D1BC; }
        .nr-agreement { border-color: rgba(223,232,217,.18); background: rgba(223,232,217,.12); border-radius: 12px; }
        .nr-agreement span { color: #C3D1BC; }
        .nr-agreement strong { color: #DFE8D9; font-size: 13px; }
        .nr-main-grid { gap: 16px; margin-bottom: 16px; }
        .nr-panel { padding: 23px 24px; }
        .nr-panel:hover { box-shadow: 0 11px 26px rgba(94,122,85,.09); }
        .nr-panel-heading { border-color: var(--border); margin-bottom: 19px; }
        .nr-panel h2 { font-family: 'Fraunces',Georgia,serif; font-size: 20px; }
        .nr-kicker { font-size: 11px; letter-spacing: .07em; color: var(--sage-dark); }
        .nr-agent, .nr-support-card, .nr-rag-item, .nr-xai-block {
          border: 1px solid var(--border);
          border-radius: 13px;
          background: #fff;
          transition: border-color .25s, background .25s, box-shadow .25s, transform .25s;
        }
        .nr-agent:hover, .nr-support-card:hover, .nr-rag-item:hover {
          transform: translateY(-2px);
          background: #F8FAF6;
          border-color: #AFC6A6;
          box-shadow: 0 7px 18px rgba(94,122,85,.09);
        }
        .nr-agent-icon { background: #DFE8D9; color: var(--sage-dark); border-radius: 10px; width: 36px; height: 36px; }
        .nr-online { color: var(--sage-dark); }
        .nr-online span { background: var(--sage); }
        .nr-prediction strong { color: var(--sage-dark); font-size: 20px; }
        .nr-confidence-track { background: var(--surface-soft); height: 7px; }
        .nr-confidence-fill { background: var(--sage); transform-origin: left; animation: nrGrow 1.1s .3s both; }
        .nr-level { background: var(--surface-soft); color: var(--sage-dark); }
        .nr-tags { margin-top: 12px; }
        .nr-tag { background: var(--surface-soft); color: var(--ink-soft); }
        .nr-xai-title { background: #F8FAF6; }
        .nr-feature-row { border-color: #E6EDE0; }
        .nr-feature-row:hover { background: #F8FAF6; }
        .nr-effect.supports { background: #E8F0E3; color: #4D6A44; }
        .nr-effect.opposes { background: #F6E9D6; color: #9A6420; }
        .nr-effect.neutral { background: #EDF2E9; color: #53624E; }
        .nr-gradcam-image { background: #F8FAF6; border-radius: 12px; }
        .nr-gradcam-image img { background: #F8FAF6; }
        .nr-warning-box { background: #F6F1E6; color: #756644; border: 1px solid #EBDFC3; border-radius: 12px; }
        .nr-rag-rank { color: var(--sage-dark); }
        .nr-rag-item h3 { font-family: 'Fraunces',Georgia,serif; font-size: 15px; }
        .nr-final-explanation { background: #F8FAF6; border-radius: 13px; border-color: var(--border); }
        .nr-disclaimer { background: var(--surface-soft); color: var(--ink-soft); border-radius: 12px; }
        .nr-disclaimer svg { color: var(--sage-dark); }
        .nr-input-item { background: #F8FAF6; border-color: var(--border); border-radius: 12px; }
        .nr-input-item strong { color: var(--ink); }
        @media (max-width: 720px) {
          .nr-hero { padding: 26px 22px; }
          .nr-top-actions { flex-wrap: wrap; }
          .nr-page { padding: 20px 14px 40px; }
          .nr-panel { padding: 20px 17px; }
        }
        @media (prefers-reduced-motion: reduce) {
          .nr-page *, .nr-page *::before, .nr-page *::after {
            animation-duration: .01ms !important;
            animation-delay: 0s !important;
            animation-iteration-count: 1 !important;
            transition-duration: .01ms !important;
          }
        }
      `}</style>

      {/* HEADER */}
      <header className="nr-topbar">
        <div className="nr-brand">
          <div className="nr-brand-mark">
            <Brain size={18} />
          </div>

          <div>
            <div className="nr-brand-name">
              NeuroGuard AI
            </div>

            <div className="nr-brand-sub">
              CLINICAL WORKSTATION
            </div>
          </div>
        </div>

        <div className="nr-top-actions">
          <button
            className="nr-outline-button"
            onClick={onBack}
          >
            <ArrowLeft size={15} />
            New analysis
          </button>

          <button
            className="nr-dark-button"
            onClick={onDashboard}
          >
            Dashboard
          </button>
        </div>
      </header>

      {/* HERO */}
      <section className="nr-hero">
        <div>
          <div className="nr-eyebrow">
            <Sparkles size={13} />
            REAL NEUROGUARD INFERENCE
          </div>

          <h1>
            NeuroGuard assessment:{" "}
            <span>{finalPrediction}</span>
          </h1>

          <p>
            NeuroGuard completed multimodal inference for{" "}
            <strong>{patientId}</strong> using the MRI,
            clinical and supporting evidence available for this assessment.
          </p>
        </div>

        <div className="nr-result-main">
          <span>FINAL PREDICTION</span>

          <div className="nr-result-line">
            <strong>{finalPrediction}</strong>
            <b>{finalConfidence}%</b>
          </div>
        </div>
      </section>

      {/* API STATUS */}
      <div className="nr-api-notice">
        <CheckCircle2 size={16} />
        React → FastAPI connection is active. The values displayed on this page
        are from the real NeuroGuard inference pipeline.
      </div>

      {/* SUMMARY */}
      <section className="nr-summary-grid">
        <SummaryCard
          icon={Brain}
          label="Patient"
          value={patientId}
        />

        <SummaryCard
          icon={Activity}
          label="Decision policy"
          value={decisionPolicy}
        />

        <SummaryCard
          icon={ShieldCheck}
          label="Clinical review"
          value={
            reviewRequired
              ? "Required"
              : "Not required"
          }
        />

        <SummaryCard
          icon={CheckCircle2}
          label="Backend mode"
          value={
            apiResult?.mode ||
            "Unknown"
          }
        />
      </section>

      {/* DECISION */}
      <section className="nr-decision">
        <div className="nr-decision-left">
          <div className="nr-decision-icon">
            <ShieldCheck size={20} />
          </div>

          <div>
            <p className="nr-kicker">
              Decision agent
            </p>

            <h2>
              {agreement
                ? "Multimodal agreement detected"
                : "Multimodal disagreement detected"}
            </h2>

            <p>
              MRI Agent predicts {mriPrediction} and Clinical Agent predicts{" "}
              {clinicalPrediction}. {decisionReason}
            </p>
          </div>
        </div>

        <div className="nr-agreement">
          <span>POLICY</span>
          <strong>{decisionPolicy}</strong>
        </div>
      </section>

      {/* AGENTS */}
      <section className="nr-main-grid">
        <div className="nr-card nr-panel">
          <div className="nr-panel-heading">
            <p className="nr-kicker">
              Primary classifiers
            </p>

            <h2>
              Diagnostic agents
            </h2>
          </div>

          <div className="nr-agent-grid">
            <AgentPrediction
              icon={ScanLine}
              name="MRI Agent"
              prediction={mriPrediction}
              confidence={mriConfidence}
            />

            <AgentPrediction
              icon={HeartPulse}
              name="Clinical Agent"
              prediction={clinicalPrediction}
              confidence={clinicalConfidence}
            />
          </div>
        </div>

        <div className="nr-card nr-panel">
          <div className="nr-panel-heading">
            <p className="nr-kicker">
              Supporting evidence
            </p>

            <h2>
              Risk & contextual agents
            </h2>
          </div>

          <SupportAgent
            icon={Dna}
            name="Genetic / Risk Agent"
            level={riskLevel}
            text={
              risk.warning ||
              `Risk evidence score: ${risk.score ?? "N/A"}`
            }
            tags={riskFlags}
          />

          <SupportAgent
            icon={FileText}
            name="Clinical NLP Agent"
            level={nlpLevel}
            text={
              nlp.summary ||
              `Text evidence score: ${nlp.score ?? "N/A"}`
            }
            tags={nlpCategories}
          />
        </div>
      </section>

      {/* PATIENT DATA */}
      <section
        className="nr-card nr-panel"
        style={{ marginBottom: "16px" }}
      >
        <div className="nr-panel-heading">
          <p className="nr-kicker">
            Inference inputs
          </p>

          <h2>
            Clinical data used by model
          </h2>
        </div>

        <div className="nr-input-data">
          <InputItem label="Patient ID" value={patientId} />
          <InputItem label="MMSE" value={clinicalInput.MMSCORE} />
          <InputItem label="CDR Global" value={clinicalInput.CDGLOBAL} />
          <InputItem label="CDR-SB" value={clinicalInput.CDRSB} />
          <InputItem label="Education" value={clinicalInput.PTEDUCAT} />
          <InputItem label="APOE" value={clinicalInput.GENOTYPE} />
          <InputItem label="Gender code" value={clinicalInput.PTGENDER} />
          <InputItem label="Race code" value={clinicalInput.PTRACCAT} />
          <InputItem label="Ethnicity code" value={clinicalInput.PTETHCAT} />
          <InputItem label="Marital code" value={clinicalInput.PTMARRY} />
          <InputItem label="Age" value={additionalFields.age} />
          <InputItem label="FAQ" value={additionalFields.faq} />
          <InputItem label="ADAS Total" value={additionalFields.adas_total} />
          <InputItem label="ADAS-13" value={additionalFields.adas13} />
        </div>
      </section>

      {/* XAI */}
      <section
        className="nr-card nr-panel"
        style={{ marginBottom: "16px" }}
      >
        <div className="nr-panel-heading">
          <p className="nr-kicker">
            Explainability agent
          </p>

          <h2>
            Feature-level model explanation
          </h2>
        </div>

        <div className="nr-xai-grid">
          <FeatureExplanation
            title="MRI Agent"
            subtitle={`${mriXai.prediction || "N/A"} · ${formatProbability(
              mriXai.prediction_probability
            )}`}
            effects={mriFeatureEffects}
          />

          <FeatureExplanation
            title="Clinical Agent"
            subtitle={`${clinicalXai.prediction || "N/A"} · ${formatProbability(
              clinicalXai.prediction_probability
            )}`}
            effects={clinicalFeatureEffects}
          />
        </div>

        {xai?.interpretation_warning && (
          <div
            className="nr-warning-box"
            style={{ marginTop: "14px" }}
          >
            {xai.interpretation_warning}
          </div>
        )}
      </section>

      {/* GRADCAM AND RAG */}
      <section className="nr-main-grid">
        <div className="nr-card nr-panel">
          <div className="nr-panel-heading">
            <p className="nr-kicker">
              MRI explainability
            </p>

            <h2>
              Grad-CAM visualization
            </h2>
          </div>

          <div
            style={{
              marginBottom: "13px",
              fontSize: "12px",
              color: "#53624E",
              lineHeight: 1.6,
            }}
          >
            Auxiliary MRIResNet3D prediction:{" "}
            <strong>
              {gradcamPrediction.class || "N/A"}
            </strong>{" "}
            ({formatProbability(gradcamPrediction.confidence)})
          </div>

          <div className="nr-gradcam-grid">
            <GradCamImage
              label="Axial"
              url={gradcamUrls.axial}
            />

            <GradCamImage
              label="Coronal"
              url={gradcamUrls.coronal}
            />

            <GradCamImage
              label="Sagittal"
              url={gradcamUrls.sagittal}
            />
          </div>

          <div className="nr-warning-box">
            {gradcamResult?.interpretation_warning ||
              "Grad-CAM visualizes the auxiliary MRIResNet3D model and does not directly explain the Gradient Boosting MRI Agent or final Decision Agent."}
          </div>
        </div>

        <div className="nr-card nr-panel">
          <div className="nr-panel-heading">
            <p className="nr-kicker">
              Medical literature RAG
            </p>

            <h2>
              Retrieved evidence
            </h2>
          </div>

          {ragEvidence.length > 0 ? (
            ragEvidence.map((item) => (
              <div
                className="nr-rag-item"
                key={item.chunk_id || item.rank}
              >
                <div className="nr-rag-rank">
                  EVIDENCE #{item.rank}
                </div>

                <h3>
                  {item.title || "Untitled source"}
                </h3>

                <div className="nr-rag-meta">
                  {item.year || "Year unavailable"}
                  {item.source_type
                    ? ` · ${item.source_type}`
                    : ""}
                </div>

                <p>
                  {item.evidence_text}
                </p>
              </div>
            ))
          ) : (
            <div className="nr-warning-box">
              No literature evidence was returned for this analysis.
            </div>
          )}
        </div>
      </section>

      {/* FINAL REPORT */}
      <section className="nr-card nr-panel">
        <div className="nr-panel-heading">
          <p className="nr-kicker">
            Clinical decision support
          </p>

          <h2>
            NeuroGuard explanation
          </h2>
        </div>

        <div className="nr-final-explanation">
          {combinedExplanation}
        </div>

        <div className="nr-disclaimer">
          <Activity size={15} />

          Feature-level effects describe how the frozen trained models respond
          when individual features are replaced with TRAIN-derived reference
          values. They should not be interpreted as causal medical effects.
        </div>

        <div className="nr-disclaimer">
          <ScanLine size={15} />

          Grad-CAM explains the auxiliary MRIResNet3D image classifier. It does
          not directly explain the Gradient Boosting MRI Agent or NeuroGuard's
          final Decision Agent.
        </div>

        <div className="nr-disclaimer">
          <CircleAlert size={15} />

          Retrieved literature provides supporting research context only and is
          not an independent diagnostic decision.
        </div>

        <div className="nr-disclaimer">
          <ShieldCheck size={15} />

          NeuroGuard AI is a research clinical decision-support system. Its
          output is not a standalone medical diagnosis and should be interpreted
          together with qualified clinical judgment.
        </div>
      </section>
    </div>
  );
}

function SummaryCard({
  icon: Icon,
  label,
  value,
}) {
  return (
    <div className="nr-card nr-summary-card">
      <div className="nr-summary-icon">
        <Icon size={17} />
      </div>

      <span>{label}</span>

      <strong>
        {value || "Not available"}
      </strong>
    </div>
  );
}

function AgentPrediction({
  icon: Icon,
  name,
  prediction,
  confidence,
}) {
  return (
    <div className="nr-agent">
      <div className="nr-agent-top">
        <div className="nr-agent-name">
          <div className="nr-agent-icon">
            <Icon size={15} />
          </div>

          <strong>{name}</strong>
        </div>

        <div className="nr-online">
          <span />
          COMPLETE
        </div>
      </div>

      <div className="nr-prediction">
        <div>
          <span>Prediction</span>
          <strong>{prediction}</strong>
        </div>

        <div className="nr-confidence">
          <span>Confidence</span>
          <b>{confidence}%</b>

          <div className="nr-confidence-track">
            <div
              className="nr-confidence-fill"
              style={{
                width: `${Math.min(
                  Math.max(
                    Number(confidence) || 0,
                    0
                  ),
                  100
                )}%`,
              }}
            />
          </div>
        </div>
      </div>
    </div>
  );
}

function SupportAgent({
  icon: Icon,
  name,
  level,
  text,
  tags = [],
}) {
  return (
    <div className="nr-support-card">
      <div className="nr-support-head">
        <div className="nr-support-name">
          <Icon size={15} />
          {name}
        </div>

        <span className="nr-level">
          {level}
        </span>
      </div>

      <p>{text}</p>

      {tags.length > 0 && (
        <div className="nr-tags">
          {tags.map((tag) => (
            <span
              className="nr-tag"
              key={tag}
            >
              {formatLabel(tag)}
            </span>
          ))}
        </div>
      )}
    </div>
  );
}

function InputItem({
  label,
  value,
}) {
  const displayedValue =
    value === undefined ||
    value === null ||
    value === ""
      ? "Not entered"
      : String(value);

  return (
    <div className="nr-input-item">
      <span>{label}</span>
      <strong>{displayedValue}</strong>
    </div>
  );
}

function FeatureExplanation({
  title,
  subtitle,
  effects,
}) {
  return (
    <div className="nr-xai-block">
      <div className="nr-xai-title">
        <strong>{title}</strong>
        <span>{subtitle}</span>
      </div>

      {effects.length > 0 ? (
        effects.slice(0, 8).map((effect) => {
          const direction =
            effect.effect_direction || "NEUTRAL";

          const className =
            direction === "SUPPORTS_PREDICTION"
              ? "supports"
              : direction === "OPPOSES_PREDICTION"
              ? "opposes"
              : "neutral";

          return (
            <div
              className="nr-feature-row"
              key={effect.feature}
            >
              <div className="nr-feature-top">
                <div className="nr-feature-name">
                  {effect.feature_label || effect.feature}
                </div>

                <span
                  className={`nr-effect ${className}`}
                >
                  {formatLabel(direction)}
                </span>
              </div>

              <div className="nr-feature-meta">
                <span>
                  Patient:{" "}
                  {formatValue(effect.patient_value)}
                </span>

                <span>
                  Reference:{" "}
                  {formatValue(effect.reference_value)}
                </span>

                <span>
                  Effect:{" "}
                  {formatEffect(effect.probability_effect)}
                </span>
              </div>
            </div>
          );
        })
      ) : (
        <div
          style={{
            padding: "20px",
            color: "#8A9985",
            fontSize: "12px",
          }}
        >
          No feature-level explanation returned.
        </div>
      )}
    </div>
  );
}

function GradCamImage({
  label,
  url,
}) {
  if (!url) {
    return (
      <div className="nr-gradcam-image">
        <div
          style={{
            padding: "40px 12px",
            textAlign: "center",
            color: "#8A9985",
            fontSize: "11px",
          }}
        >
          Image unavailable
        </div>

        <span>{label}</span>
      </div>
    );
  }

  return (
    <div className="nr-gradcam-image">
      <img
        src={`${API_BASE}${url}`}
        alt={`${label} Grad-CAM`}
      />

      <span>
        {label}
      </span>
    </div>
  );
}

function formatProbability(value) {
  if (
    value === undefined ||
    value === null ||
    Number.isNaN(Number(value))
  ) {
    return "N/A";
  }

  return `${(Number(value) * 100).toFixed(2)}%`;
}

function formatEffect(value) {
  if (
    value === undefined ||
    value === null ||
    Number.isNaN(Number(value))
  ) {
    return "N/A";
  }

  const number =
    Number(value) * 100;

  return `${number >= 0 ? "+" : ""}${number.toFixed(2)} pp`;
}

function formatValue(value) {
  if (
    value === undefined ||
    value === null ||
    value === ""
  ) {
    return "Missing";
  }

  if (
    typeof value === "number" &&
    Number.isFinite(value)
  ) {
    return Number.isInteger(value)
      ? String(value)
      : value.toFixed(3);
  }

  return String(value);
}

function formatLabel(value) {
  if (!value) {
    return "N/A";
  }

  return String(value)
    .replaceAll("_", " ")
    .toLowerCase()
    .replace(/\b\w/g, (letter) =>
      letter.toUpperCase()
    );
}

export default AnalysisResults;