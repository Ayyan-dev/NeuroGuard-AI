import { useState } from "react";
import {
  ArrowLeft,
  ArrowRight,
  Brain,
  Check,
  ChevronLeft,
  Dna,
  FileText,
  HeartPulse,
  ScanLine,
  Sparkles,
  Upload,
  UserRound,
  LoaderCircle,
  CircleAlert,
} from "lucide-react";

const steps = [
  { id: 1, title: "Patient", subtitle: "Basic details", icon: UserRound },
  { id: 2, title: "MRI", subtitle: "Brain scan", icon: ScanLine },
  { id: 3, title: "Clinical", subtitle: "Assessment", icon: HeartPulse },
  { id: 4, title: "Risk", subtitle: "Genetic & history", icon: Dna },
  { id: 5, title: "Clinical note", subtitle: "Text evidence", icon: FileText },
  { id: 6, title: "Review", subtitle: "Confirm inputs", icon: Check },
];

function NewAnalysis({ onBack, onRunAnalysis }) {
  const [currentStep, setCurrentStep] = useState(1);
  const [mriFile, setMriFile] = useState(null);
  const [isSubmitting, setIsSubmitting] = useState(false);
  const [submitError, setSubmitError] = useState("");

  const [form, setForm] = useState({
    patientId: "",
    age: "",
    gender: "",
    education: "",
    race: "",
    ethnicity: "",
    maritalStatus: "",

    mmse: "",
    cdglobal: "",
    cdrsb: "",
    faq: "",
    adasTotal: "",
    adas13: "",

    apoe: "",

    familyMother: "unknown",
    familyFather: "unknown",
    familySibling: "unknown",

    cardiovascular: "unknown",
    endocrine: "unknown",
    neurological: "unknown",
    headInjury: "unknown",
    psychiatric: "unknown",

    clinicalNote: "",
  });

  const updateField = (field, value) => {
    setForm((previous) => ({
      ...previous,
      [field]: value,
    }));

    if (submitError) {
      setSubmitError("");
    }
  };

  const isValidNifti = (file) => {
    if (!file?.name) return false;
    const name = file.name.toLowerCase();
    return name.endsWith(".nii") || name.endsWith(".nii.gz");
  };

  const validateNumber = (
    label,
    value,
    minimum = null,
    maximum = null
  ) => {
    if (value === "" || value === null || value === undefined) return "";

    const numeric = Number(value);

    if (!Number.isFinite(numeric)) {
      return `${label} must be a valid number.`;
    }

    if (minimum !== null && numeric < minimum) {
      return `${label} must be at least ${minimum}.`;
    }

    if (maximum !== null && numeric > maximum) {
      return `${label} must be at most ${maximum}.`;
    }

    return "";
  };

  const validateStep = (step) => {
    if (step === 1) {
      if (!form.patientId.trim()) {
        return "Patient ID is required.";
      }

      return (
        validateNumber("Age", form.age, 18, 120) ||
        validateNumber("Years of education", form.education, 0, 30)
      );
    }

    if (step === 2) {
      if (!mriFile) {
        return "Please upload a structural MRI before continuing.";
      }

      if (!isValidNifti(mriFile)) {
        return "MRI must be a NIfTI file ending in .nii or .nii.gz.";
      }

      return "";
    }

    if (step === 3) {
      return (
        validateNumber("MMSE score", form.mmse, 0, 30) ||
        validateNumber("CDR Sum of Boxes", form.cdrsb, 0, 18) ||
        validateNumber("FAQ total", form.faq, 0, 30) ||
        validateNumber("ADAS total score", form.adasTotal, 0, null) ||
        validateNumber("ADAS-13 score", form.adas13, 0, null)
      );
    }

    return "";
  };

  const nextStep = () => {
    const error = validateStep(currentStep);

    if (error) {
      setSubmitError(error);
      return;
    }

    setSubmitError("");

    if (currentStep < 6) {
      setCurrentStep((previous) => previous + 1);
      window.scrollTo({ top: 0, behavior: "smooth" });
    }
  };

  const previousStep = () => {
    if (currentStep > 1) {
      setSubmitError("");
      setCurrentStep((previous) => previous - 1);
      window.scrollTo({ top: 0, behavior: "smooth" });
    }
  };

  const goToStep = (targetStep) => {
    if (targetStep <= currentStep) {
      setSubmitError("");
      setCurrentStep(targetStep);
      return;
    }

    for (let step = currentStep; step < targetStep; step += 1) {
      const error = validateStep(step);

      if (error) {
        setCurrentStep(step);
        setSubmitError(error);
        return;
      }
    }

    setSubmitError("");
    setCurrentStep(targetStep);
  };

  const handleMRI = (event) => {
    const file = event.target.files?.[0];
    if (!file) return;

    if (!isValidNifti(file)) {
      setMriFile(null);
      setSubmitError(
        "MRI must be a NIfTI file ending in .nii or .nii.gz."
      );
      event.target.value = "";
      return;
    }

    setSubmitError("");
    setMriFile(file);
  };

  const handleSubmit = async () => {
    setSubmitError("");

    for (const step of [1, 2, 3]) {
      const error = validateStep(step);

      if (error) {
        setCurrentStep(step);
        setSubmitError(error);
        return;
      }
    }

    try {
      setIsSubmitting(true);

      const data = new FormData();

      data.append("patient_id", form.patientId.trim());
      data.append("age", form.age);
      data.append("gender", form.gender);
      data.append("education", form.education);
      data.append("race", form.race);
      data.append("ethnicity", form.ethnicity);
      data.append("marital_status", form.maritalStatus);

      data.append("mmse", form.mmse);
      data.append("cdglobal", form.cdglobal);
      data.append("cdrsb", form.cdrsb);
      data.append("faq", form.faq);
      data.append("adas_total", form.adasTotal);
      data.append("adas13", form.adas13);

      data.append("apoe", form.apoe);

      data.append("family_mother", form.familyMother);
      data.append("family_father", form.familyFather);
      data.append("family_sibling", form.familySibling);

      data.append("cardiovascular", form.cardiovascular);
      data.append("endocrine", form.endocrine);
      data.append("neurological", form.neurological);
      data.append("head_injury", form.headInjury);
      data.append("psychiatric", form.psychiatric);

      data.append("clinical_note", form.clinicalNote);

      if (mriFile) {
        data.append("mri_file", mriFile);
      }

      const response = await fetch("http://127.0.0.1:8000/api/analyze", {
        method: "POST",
        body: data,
      });

      const result = await response.json();

      if (!response.ok || result.success === false) {
        throw new Error(
          result.detail ||
            result.error ||
            "NeuroGuard analysis request failed."
        );
      }

      console.log("FastAPI response:", result);
      onRunAnalysis(result);
    } catch (error) {
      console.error(error);
      setSubmitError(
        error.message || "Could not connect to the NeuroGuard backend."
      );
    } finally {
      setIsSubmitting(false);
    }
  };

  return (
    <div className="na-page">
      <style>{`
@import url('https://fonts.googleapis.com/css2?family=Fraunces:opsz,wght@9..144,500;9..144,600&family=DM+Sans:wght@400;500;600;700&family=DM+Mono:wght@400;500&display=swap');

.na-page {
  --bg: #F3F6F0;
  --surface: #FFFFFF;
  --surface-soft: #EDF2E9;
  --border: #D5DFCF;
  --ink: #1E2A1B;
  --ink-soft: #53624E;
  --ink-faint: #8A9985;
  --brand: #79966F;
  --brand-hover: #5E7A55;
  --brand-soft: #DFE8D9;
  --deep: #27371F;
  min-height: 100vh;
  padding: 28px clamp(16px, 4vw, 48px) 64px;
  background: var(--bg);
  color: var(--ink);
  font-family: 'DM Sans', system-ui, sans-serif;
  box-sizing: border-box;
  overflow: hidden;
  position: relative;
  isolation: isolate;
}
.na-page::before {
  content: '';
  position: absolute;
  z-index: -1;
  top: -170px;
  right: -170px;
  width: 520px;
  height: 520px;
  border-radius: 50%;
  background: radial-gradient(circle, #DFE8D9 0%, rgba(223,232,217,0) 70%);
  pointer-events: none;
  animation: naDrift 18s ease-in-out infinite alternate;
}
.na-page *, .na-page *::before, .na-page *::after { box-sizing: border-box; }
.na-page button, .na-page input, .na-page select, .na-page textarea { font-family: inherit; }
.na-page h1, .na-page h2, .na-page h3 {
  font-family: 'Fraunces', Georgia, serif;
  font-weight: 600;
  letter-spacing: -.012em;
}
.na-page :focus-visible { outline: 2px solid var(--sage, #79966F); outline-offset: 3px; }
@keyframes naRise { from { opacity: 0; transform: translateY(17px); } to { opacity: 1; transform: translateY(0); } }
@keyframes naDrift { to { transform: translate(-60px, 45px) scale(1.12); } }
@keyframes naSpin { to { transform: rotate(360deg); } }
@keyframes naPulse { 0% { box-shadow: 0 0 0 0 rgba(121,150,111,.4); } 100% { box-shadow: 0 0 0 10px rgba(121,150,111,0); } }
@keyframes naShine { to { transform: translateX(270%) skewX(-20deg); } }

.na-top {
  position: relative;
  display: flex;
  justify-content: space-between;
  align-items: center;
  flex-wrap: wrap;
  gap: 16px;
  padding: 6px 0 22px;
  margin-bottom: 26px;
  border-bottom: 1px solid var(--border);
  animation: naRise .55s both;
}
.na-brand { display: flex; align-items: center; gap: 11px; }
.na-brand-mark {
  width: 38px;
  height: 38px;
  border-radius: 11px;
  display: grid;
  place-items: center;
  background: var(--brand);
  color: #fff;
  animation: naPulse 2.8s infinite;
}
.na-brand-name { font-family: 'Fraunces', Georgia, serif; font-size: 18px; font-weight: 600; }
.na-brand-sub { margin-top: 1px; color: var(--ink-faint); font-size: 12px; letter-spacing: 0; }
.na-back {
  display: inline-flex; align-items: center; justify-content: center; gap: 8px;
  padding: 10px 14px; border: 1px solid var(--border);
  border-radius: 11px; background: var(--surface);
  font-size: 13px; font-weight: 600; color: var(--ink-soft);
  cursor: pointer; transition: background .2s, color .2s, border-color .2s, transform .2s;
}
.na-back:hover:not(:disabled) { background: var(--brand-soft); border-color: var(--brand); color: var(--deep); transform: translateY(-2px); }

.na-hero {
  position: relative;
  isolation: isolate;
  overflow: hidden;
  display: flex;
  justify-content: space-between;
  align-items: center;
  gap: 24px;
  flex-wrap: wrap;
  padding: 34px 36px;
  margin-bottom: 22px;
  border-radius: 22px;
  background: linear-gradient(135deg, #27371F 0%, #3A5030 60%, #4B6640 100%);
  animation: naRise .65s .08s both;
}
.na-hero::before, .na-hero::after {
  content: ''; position: absolute; z-index: -1; pointer-events: none;
  border: 1px dashed rgba(223,232,217,.28); border-radius: 50%;
}
.na-hero::before { width: 340px; height: 340px; right: -68px; top: -120px; animation: naSpin 42s linear infinite; }
.na-hero::after { width: 210px; height: 210px; right: 45px; top: -36px; border-style: solid; border-color: rgba(223,232,217,.16); }
.na-eyebrow {
  display: inline-flex; align-items: center; gap: 7px;
  padding: 6px 12px; margin-bottom: 15px;
  border-radius: 100px; background: rgba(223,232,217,.12);
  color: #DFE8D9; font-size: 12px; font-weight: 600; letter-spacing: 0;
}
.na-hero h1 { margin: 0; font-size: clamp(29px, 3.6vw, 40px); color: white; }
.na-hero h1 span { color: #DFE8D9; font-style: italic; }
.na-hero p { max-width: 660px; margin: 12px 0 0; color: #C3D1BC; font-size: 15px; line-height: 1.65; }
.na-case-status {
  flex-shrink: 0; padding: 10px 15px;
  border: 1px solid rgba(223,232,217,.24); border-radius: 100px;
  background: rgba(223,232,217,.12); color: #E6EEDD;
  font: 500 12px 'DM Mono', monospace; letter-spacing: .025em;
}

.na-stepper {
  display: grid; grid-template-columns: repeat(6, minmax(0,1fr)); gap: 9px;
  padding: 13px; margin-bottom: 18px; border: 1px solid var(--border);
  border-radius: 18px; background: var(--surface);
  animation: naRise .7s .15s both;
}
.na-step {
  display: flex; align-items: center; gap: 10px; min-width: 0;
  padding: 12px 11px; border: 1px solid transparent;
  border-radius: 12px; background: transparent;
  text-align: left; color: var(--ink-faint); cursor: pointer;
  transition: background .25s, border-color .25s, transform .25s, color .25s;
}
.na-step:hover:not(:disabled) { background: var(--surface-soft); transform: translateY(-2px); }
.na-step.active { background: var(--brand-soft); border-color: #C8D8C1; color: var(--deep); }
.na-step.complete { color: var(--brand-hover); }
.na-step-icon {
  flex-shrink: 0; display: grid; place-items: center;
  width: 34px; height: 34px; border-radius: 10px;
  border: 1px solid var(--border); background: #fff; color: var(--ink-faint);
}
.na-step.active .na-step-icon { background: var(--brand); border-color: var(--brand); color: #fff; }
.na-step.complete .na-step-icon { background: #E8F0E3; border-color: #D5E2CE; color: var(--brand-hover); }
.na-step strong { display: block; font-size: 12.5px; font-weight: 700; }
.na-step small { display: block; margin-top: 3px; font-size: 11px; color: var(--ink-faint); }

.na-content { display: grid; grid-template-columns: minmax(0,1fr) 280px; gap: 18px; align-items: start; }
.na-card {
  min-width: 0; background: var(--surface); border: 1px solid var(--border);
  border-radius: 18px; box-shadow: 0 2px 6px rgba(39,55,31,.018);
  transition: box-shadow .25s, border-color .25s;
  animation: naRise .7s .22s both;
}
.na-card:hover { box-shadow: 0 12px 32px rgba(94,122,85,.09); }
.na-form-card { padding: 27px; min-height: 520px; }
.na-section-header { display: flex; align-items: flex-start; gap: 13px; padding-bottom: 21px; margin-bottom: 24px; border-bottom: 1px solid var(--border); }
.na-section-icon {
  flex-shrink: 0; display: grid; place-items: center;
  width: 42px; height: 42px; border-radius: 12px;
  background: var(--brand-soft); color: var(--brand-hover);
}
.na-section-header h2 { margin: 1px 0 0; font-size: 22px; }
.na-section-header p { margin: 7px 0 0; color: var(--ink-faint); font-size: 13px; line-height: 1.55; }
.na-grid { display: grid; grid-template-columns: repeat(2,minmax(0,1fr)); gap: 20px 18px; }
.na-field { display: flex; flex-direction: column; gap: 8px; min-width: 0; }
.na-field label, .na-tristate label { font-size: 12.5px; font-weight: 600; color: var(--ink-soft); }
.na-required { color: #BD7040; font-weight: 700; }
.na-optional { margin-left: 5px; font-size: 11px; font-weight: 500; color: var(--ink-faint); }
.na-field input, .na-field select, .na-field textarea, .na-tristate select {
  width: 100%; min-width: 0; padding: 12px 13px;
  border: 1px solid var(--border); border-radius: 11px;
  background: #fff; color: var(--ink); font-size: 13.5px;
  outline: none; transition: border-color .2s, box-shadow .2s, background .2s;
}
.na-field input::placeholder, .na-field textarea::placeholder { color: #9EAD98; }
.na-field input:hover, .na-field select:hover, .na-field textarea:hover, .na-tristate select:hover { border-color: #B2C6AA; }
.na-field input:focus, .na-field select:focus, .na-field textarea:focus, .na-tristate select:focus {
  border-color: var(--brand); box-shadow: 0 0 0 4px rgba(223,232,217,.85);
}
.na-field textarea { min-height: 220px; resize: vertical; line-height: 1.7; }
.na-help { color: var(--ink-faint); font-size: 12px; line-height: 1.6; }

.na-upload {
  display: flex; flex-direction: column; align-items: center; justify-content: center;
  min-height: 310px; padding: 28px; border: 1.5px dashed #A7BEA0;
  border-radius: 16px; background: linear-gradient(150deg,#F7FAF5,#EDF2E9);
  text-align: center; cursor: pointer;
  transition: border-color .2s, background .2s, transform .2s;
}
.na-upload:hover { border-color: var(--brand-hover); background: var(--brand-soft); transform: translateY(-2px); }
.na-upload-icon { display: grid; place-items: center; width: 60px; height: 60px; margin-bottom: 17px; border-radius: 17px; background: var(--brand-soft); color: var(--brand-hover); }
.na-upload h3 { margin: 0 0 8px; font-size: 20px; }
.na-upload p { margin: 0; color: var(--ink-soft); font-size: 13px; line-height: 1.65; }
.na-upload-button { margin-top: 18px; padding: 11px 18px; border-radius: 11px; background: var(--deep); color: #fff; font-size: 13px; font-weight: 600; }
.na-file { display: flex; align-items: center; gap: 10px; margin-top: 16px; padding: 14px 16px; border-radius: 11px; background: #E8F0E3; color: #3F5A37; font: 500 12.5px 'DM Mono',monospace; overflow-wrap: anywhere; }

.na-check-section { margin-top: 25px; }
.na-check-section h3 { margin: 0 0 13px; font-size: 18px; }
.na-tristate-grid { display: grid; grid-template-columns: repeat(2,minmax(0,1fr)); gap: 12px; }
.na-tristate { min-width: 0; padding: 14px; border: 1px solid var(--border); border-radius: 12px; background: #F8FAF6; transition: border-color .2s; }
.na-tristate:hover { border-color: #B2C6AA; }
.na-tristate label { display: block; margin-bottom: 8px; }
.na-review-grid { display: grid; grid-template-columns: repeat(2,minmax(0,1fr)); gap: 12px; }
.na-review-item { padding: 15px 16px; background: #F8FAF6; border: 1px solid var(--border); border-radius: 12px; }
.na-review-item.full { grid-column: 1/-1; }
.na-review-item span { display: block; margin-bottom: 6px; font-size: 11px; color: var(--ink-faint); }
.na-review-item strong { font-size: 13px; font-weight: 600; color: var(--deep); overflow-wrap: anywhere; white-space: pre-wrap; }

.na-info { position: sticky; top: 20px; padding: 21px; background: linear-gradient(160deg,#fff 25%,#F2F7EF 100%); }
.na-info-title { display: flex; align-items: center; gap: 9px; padding-bottom: 16px; margin-bottom: 17px; border-bottom: 1px solid var(--border); }
.na-info-title svg { color: var(--brand-hover); }
.na-info-title strong { font: 600 17px 'Fraunces',Georgia,serif; }
.na-info-step { margin-bottom: 20px; }
.na-info-step span { display: block; margin-bottom: 6px; text-transform: uppercase; letter-spacing: .06em; font: 500 10px 'DM Mono',monospace; color: var(--ink-faint); }
.na-info-step strong { font-size: 13px; font-weight: 600; color: var(--ink); }
.na-info p { color: var(--ink-soft); font-size: 12.5px; line-height: 1.7; }
.na-privacy { margin-top: 17px; padding: 14px; border: 1px solid #D5E1CD; border-radius: 11px; background: var(--brand-soft); color: var(--ink-soft); font-size: 11.5px; line-height: 1.65; }
.na-error { display: flex; align-items: center; gap: 10px; margin-top: 20px; padding: 13px 15px; border: 1px solid #EDD6BB; border-radius: 12px; background: #FBF1E5; color: #895520; font-size: 12.5px; }
.na-navigation { display: flex; justify-content: space-between; align-items: center; gap: 12px; margin-top: 28px; padding-top: 23px; border-top: 1px solid var(--border); }
.na-secondary, .na-primary { display: inline-flex; justify-content: center; align-items: center; gap: 8px; padding: 13px 17px; border: none; border-radius: 12px; font-size: 13.5px; font-weight: 600; cursor: pointer; transition: background .2s, color .2s, transform .2s, box-shadow .2s; }
.na-secondary { background: var(--surface-soft); color: var(--ink-soft); }
.na-secondary:hover:not(:disabled) { background: var(--brand-soft); color: var(--deep); transform: translateY(-2px); }
.na-primary { background: var(--deep); color: #fff; }
.na-primary:hover:not(:disabled) { background: var(--brand-hover); transform: translateY(-2px); box-shadow: 0 10px 22px rgba(39,55,31,.18); }
.na-secondary:disabled, .na-primary:disabled, .na-back:disabled, .na-step:disabled { opacity: .55; cursor: not-allowed; }
.na-spin { animation: naSpin .9s linear infinite; }

@media(max-width: 1050px) {
  .na-stepper { grid-template-columns: repeat(3,minmax(0,1fr)); }
  .na-content { grid-template-columns: 1fr; }
  .na-info { position: static; }
}
@media(max-width: 650px) {
  .na-page { padding: 20px 14px 40px; }
  .na-hero { align-items: flex-start; flex-direction: column; padding: 27px 23px; }
  .na-hero h1 { font-size: 30px; }
  .na-stepper { grid-template-columns: repeat(2,minmax(0,1fr)); gap: 6px; padding: 9px; }
  .na-step { gap: 8px; padding: 10px 8px; }
  .na-step strong { font-size: 12px; }
  .na-step small { font-size: 10px; }
  .na-form-card { padding: 20px 16px; }
  .na-grid, .na-tristate-grid, .na-review-grid { grid-template-columns: 1fr; }
  .na-navigation { align-items: stretch; }
  .na-navigation .na-secondary, .na-navigation .na-primary { padding: 12px; }
}
@media(prefers-reduced-motion: reduce) {
  .na-page *, .na-page *::before, .na-page *::after {
    animation-duration: .01ms !important;
    animation-iteration-count: 1 !important;
    transition-duration: .01ms !important;
  }
}
      `}</style>

      <header className="na-top">
        <div className="na-brand">
          <div className="na-brand-mark">
            <Brain size={18} />
          </div>

          <div>
            <div className="na-brand-name">NeuroGuard AI</div>
            <div className="na-brand-sub">CLINICAL WORKSTATION</div>
          </div>
        </div>

        <button className="na-back" onClick={onBack} disabled={isSubmitting}>
          <ArrowLeft size={15} />
          Dashboard
        </button>
      </header>

      <section className="na-hero">
        <div>
          <div className="na-eyebrow">
            <Sparkles size={13} />
            NEW MULTIMODAL ASSESSMENT
          </div>

          <h1>
            New patient <span>analysis</span>
          </h1>

          <p>
            Enter patient information and multimodal clinical evidence.
            NeuroGuard will combine MRI, clinical, genetic, medical-history and
            textual evidence for explainable dementia assessment.
          </p>
        </div>

        <div className="na-case-status">STEP {currentStep} / 6</div>
      </section>

      <section className="na-stepper">
        {steps.map((step) => {
          const Icon = step.icon;
          let state = "";

          if (currentStep === step.id) state = "active";
          if (currentStep > step.id) state = "complete";

          return (
            <button
              key={step.id}
              className={`na-step ${state}`}
              onClick={() => goToStep(step.id)}
              disabled={isSubmitting}
            >
              <div className="na-step-icon">
                {currentStep > step.id ? (
                  <Check size={15} />
                ) : (
                  <Icon size={15} />
                )}
              </div>

              <div>
                <strong>{step.title}</strong>
                <small>{step.subtitle}</small>
              </div>
            </button>
          );
        })}
      </section>

      <section className="na-content">
        <div className="na-card na-form-card">
          {currentStep === 1 && (
            <PatientStep form={form} updateField={updateField} />
          )}

          {currentStep === 2 && (
            <MRIStep mriFile={mriFile} handleMRI={handleMRI} />
          )}

          {currentStep === 3 && (
            <ClinicalStep form={form} updateField={updateField} />
          )}

          {currentStep === 4 && (
            <RiskStep form={form} updateField={updateField} />
          )}

          {currentStep === 5 && (
            <NoteStep form={form} updateField={updateField} />
          )}

          {currentStep === 6 && (
            <ReviewStep form={form} mriFile={mriFile} />
          )}

          {submitError && (
            <div className="na-error">
              <CircleAlert size={16} />
              {submitError}
            </div>
          )}

          <div className="na-navigation">
            <button
              className="na-secondary"
              onClick={previousStep}
              disabled={currentStep === 1 || isSubmitting}
            >
              <ChevronLeft size={16} />
              Previous
            </button>

            {currentStep < 6 ? (
              <button
                className="na-primary"
                onClick={nextStep}
                disabled={isSubmitting}
              >
                Continue
                <ArrowRight size={16} />
              </button>
            ) : (
              <button
                className="na-primary"
                onClick={handleSubmit}
                disabled={isSubmitting}
              >
                {isSubmitting ? (
                  <>
                    <LoaderCircle className="na-spin" size={16} />
                    Sending to NeuroGuard...
                  </>
                ) : (
                  <>
                    <Brain size={16} />
                    Run NeuroGuard Analysis
                  </>
                )}
              </button>
            )}
          </div>
        </div>

        <aside className="na-card na-info">
          <div className="na-info-title">
            <Brain size={17} />
            <strong>Assessment progress</strong>
          </div>

          <div className="na-info-step">
            <span>Current stage</span>
            <strong>{steps[currentStep - 1].title}</strong>
          </div>

          <div className="na-info-step">
            <span>Evidence modalities</span>
            <strong>MRI + Clinical + Risk + NLP</strong>
          </div>

          <div className="na-info-step">
            <span>Decision classes</span>
            <strong>CN · MCI · AD</strong>
          </div>

          <div className="na-info-step">
            <span>Explainability</span>
            <strong>Feature XAI + Grad-CAM</strong>
          </div>

          <p>
            Patient ID and structural MRI are required. Other fields should be
            entered only when genuinely available.
          </p>

          <div className="na-privacy">
            NeuroGuard is designed as a clinical decision-support research
            system. Predictions should be interpreted together with clinical
            judgment.
          </div>
        </aside>
      </section>
    </div>
  );
}

function SectionHeader({ icon: Icon, title, description }) {
  return (
    <div className="na-section-header">
      <div className="na-section-icon">
        <Icon size={19} />
      </div>

      <div>
        <h2>{title}</h2>
        <p>{description}</p>
      </div>
    </div>
  );
}

function Field({ label, children, required = false }) {
  return (
    <div className="na-field">
      <label>
        {label}
        {required ? (
          <span className="na-required"> *</span>
        ) : (
          <span className="na-optional">optional</span>
        )}
      </label>
      {children}
    </div>
  );
}

function PatientStep({ form, updateField }) {
  return (
    <>
      <SectionHeader
        icon={UserRound}
        title="Patient details"
        description="Enter the basic demographic information for this assessment."
      />

      <div className="na-grid">
        <Field label="Patient ID" required>
          <input
            value={form.patientId}
            onChange={(e) => updateField("patientId", e.target.value)}
            placeholder="e.g. NG-2026-001"
          />
        </Field>

        <Field label="Age">
          <input
            type="number"
            min="18"
            max="120"
            value={form.age}
            onChange={(e) => updateField("age", e.target.value)}
            placeholder="e.g. 72"
          />
        </Field>

        <Field label="Gender">
          <select
            value={form.gender}
            onChange={(e) => updateField("gender", e.target.value)}
          >
            <option value="">Not available</option>
            <option value="Male">Male</option>
            <option value="Female">Female</option>
          </select>
        </Field>

        <Field label="Years of education">
          <input
            type="number"
            min="0"
            max="30"
            value={form.education}
            onChange={(e) => updateField("education", e.target.value)}
            placeholder="e.g. 16"
          />
        </Field>

        <Field label="Race code">
          <input
            type="number"
            value={form.race}
            onChange={(e) => updateField("race", e.target.value)}
            placeholder="ADNI-compatible code"
          />
        </Field>

        <Field label="Ethnicity code">
          <input
            type="number"
            value={form.ethnicity}
            onChange={(e) => updateField("ethnicity", e.target.value)}
            placeholder="ADNI-compatible code"
          />
        </Field>

        <Field label="Marital status code">
          <input
            type="number"
            value={form.maritalStatus}
            onChange={(e) => updateField("maritalStatus", e.target.value)}
            placeholder="ADNI-compatible code"
          />
        </Field>
      </div>

      <p className="na-help" style={{ marginTop: 16 }}>
        Race, ethnicity and marital-status codes are optional frozen-model
        inputs. Leave them blank if they are not genuinely available.
      </p>
    </>
  );
}

function MRIStep({ mriFile, handleMRI }) {
  return (
    <>
      <SectionHeader
        icon={ScanLine}
        title="Structural MRI"
        description="Upload the patient's structural brain MRI for NeuroGuard MRI analysis."
      />

      <label className="na-upload">
        <input
          type="file"
          accept=".nii,.nii.gz"
          onChange={handleMRI}
          hidden
        />

        <div className="na-upload-icon">
          <Upload size={24} />
        </div>

        <h3>Upload brain MRI</h3>

        <p>
          Select a NIfTI structural MRI file.
          <br />
          Required format: .nii or .nii.gz
        </p>

        <span className="na-upload-button">Choose MRI file</span>
      </label>

      {mriFile && (
        <div className="na-file">
          <Check size={16} />
          {mriFile.name}
        </div>
      )}
    </>
  );
}

function ClinicalStep({ form, updateField }) {
  return (
    <>
      <SectionHeader
        icon={HeartPulse}
        title="Clinical assessment"
        description="Enter cognitive and functional assessment scores available for the patient."
      />

      <div className="na-grid">
        <Field label="MMSE score">
          <input
            type="number"
            min="0"
            max="30"
            value={form.mmse}
            onChange={(e) => updateField("mmse", e.target.value)}
            placeholder="0 – 30"
          />
        </Field>

        <Field label="CDR Global">
          <select
            value={form.cdglobal}
            onChange={(e) => updateField("cdglobal", e.target.value)}
          >
            <option value="">Not available</option>
            <option value="0">0</option>
            <option value="0.5">0.5</option>
            <option value="1">1</option>
            <option value="2">2</option>
            <option value="3">3</option>
          </select>
        </Field>

        <Field label="CDR Sum of Boxes">
          <input
            type="number"
            min="0"
            max="18"
            step="0.5"
            value={form.cdrsb}
            onChange={(e) => updateField("cdrsb", e.target.value)}
            placeholder="0 – 18"
          />
        </Field>

        <Field label="FAQ total">
          <input
            type="number"
            min="0"
            max="30"
            value={form.faq}
            onChange={(e) => updateField("faq", e.target.value)}
            placeholder="0 – 30"
          />
        </Field>

        <Field label="ADAS total score">
          <input
            type="number"
            min="0"
            step="0.1"
            value={form.adasTotal}
            onChange={(e) => updateField("adasTotal", e.target.value)}
            placeholder="ADAS total"
          />
        </Field>

        <Field label="ADAS-13">
          <input
            type="number"
            min="0"
            step="0.1"
            value={form.adas13}
            onChange={(e) => updateField("adas13", e.target.value)}
            placeholder="ADAS-13 score"
          />
        </Field>
      </div>
    </>
  );
}

function TriStateField({ label, value, onChange }) {
  return (
    <div className="na-tristate">
      <label>{label}</label>

      <select value={value} onChange={(e) => onChange(e.target.value)}>
        <option value="unknown">Unknown / not available</option>
        <option value="no">No</option>
        <option value="yes">Yes</option>
      </select>
    </div>
  );
}

function RiskStep({ form, updateField }) {
  return (
    <>
      <SectionHeader
        icon={Dna}
        title="Genetic and medical risk"
        description="Provide APOE, family-history and relevant medical-history evidence. Unknown values remain missing rather than being treated as No."
      />

      <div className="na-grid">
        <Field label="APOE genotype">
          <select
            value={form.apoe}
            onChange={(e) => updateField("apoe", e.target.value)}
          >
            <option value="">Not available</option>
            <option value="2/2">2/2</option>
            <option value="2/3">2/3</option>
            <option value="2/4">2/4</option>
            <option value="3/3">3/3</option>
            <option value="3/4">3/4</option>
            <option value="4/4">4/4</option>
          </select>
        </Field>
      </div>

      <div className="na-check-section">
        <h3>Family history of Alzheimer's disease</h3>

        <div className="na-tristate-grid">
          <TriStateField
            label="Mother"
            value={form.familyMother}
            onChange={(value) => updateField("familyMother", value)}
          />
          <TriStateField
            label="Father"
            value={form.familyFather}
            onChange={(value) => updateField("familyFather", value)}
          />
          <TriStateField
            label="Sibling"
            value={form.familySibling}
            onChange={(value) => updateField("familySibling", value)}
          />
        </div>
      </div>

      <div className="na-check-section">
        <h3>Relevant medical history</h3>

        <div className="na-tristate-grid">
          <TriStateField
            label="Cardiovascular condition"
            value={form.cardiovascular}
            onChange={(value) => updateField("cardiovascular", value)}
          />
          <TriStateField
            label="Endocrine condition"
            value={form.endocrine}
            onChange={(value) => updateField("endocrine", value)}
          />
          <TriStateField
            label="Neurological condition"
            value={form.neurological}
            onChange={(value) => updateField("neurological", value)}
          />
          <TriStateField
            label="History of head injury"
            value={form.headInjury}
            onChange={(value) => updateField("headInjury", value)}
          />
          <TriStateField
            label="Psychiatric history"
            value={form.psychiatric}
            onChange={(value) => updateField("psychiatric", value)}
          />
        </div>
      </div>
    </>
  );
}

function NoteStep({ form, updateField }) {
  return (
    <>
      <SectionHeader
        icon={FileText}
        title="Clinical note"
        description="Add observations that the Clinical NLP Agent can analyze for contextual evidence."
      />

      <div className="na-field">
        <label>
          Clinical observations
          <span className="na-optional">optional</span>
        </label>

        <textarea
          value={form.clinicalNote}
          onChange={(e) => updateField("clinicalNote", e.target.value)}
          placeholder="Example: Patient reports progressive short-term memory difficulty over the previous year, frequently misplaces objects and requires increasing assistance with daily activities..."
        />

        <span className="na-help">
          Include relevant memory, orientation, language, functional or
          progression observations when available.
        </span>
      </div>
    </>
  );
}

function ReviewStep({ form, mriFile }) {
  const displayTriState = (value) => {
    if (value === "yes") return "Yes";
    if (value === "no") return "No";
    return "Unknown";
  };

  return (
    <>
      <SectionHeader
        icon={Check}
        title="Review assessment"
        description="Confirm the available patient information before starting NeuroGuard."
      />

      <div className="na-review-grid">
        <ReviewItem label="Patient ID" value={form.patientId || "Not entered"} />
        <ReviewItem label="Age" value={form.age || "Not entered"} />
        <ReviewItem label="Gender" value={form.gender || "Not entered"} />
        <ReviewItem
          label="Education"
          value={form.education ? `${form.education} years` : "Not entered"}
        />

        <ReviewItem label="Race code" value={form.race || "Not entered"} />
        <ReviewItem
          label="Ethnicity code"
          value={form.ethnicity || "Not entered"}
        />
        <ReviewItem
          label="Marital status code"
          value={form.maritalStatus || "Not entered"}
        />

        <ReviewItem
          label="MRI"
          value={mriFile ? mriFile.name : "No MRI selected"}
        />

        <ReviewItem label="MMSE" value={form.mmse || "Not entered"} />
        <ReviewItem label="CDR Global" value={form.cdglobal || "Not entered"} />
        <ReviewItem label="CDR-SB" value={form.cdrsb || "Not entered"} />
        <ReviewItem label="FAQ" value={form.faq || "Not entered"} />
        <ReviewItem label="ADAS Total" value={form.adasTotal || "Not entered"} />
        <ReviewItem label="ADAS-13" value={form.adas13 || "Not entered"} />
        <ReviewItem label="APOE" value={form.apoe || "Not entered"} />

        <ReviewItem
          label="Mother AD history"
          value={displayTriState(form.familyMother)}
        />
        <ReviewItem
          label="Father AD history"
          value={displayTriState(form.familyFather)}
        />
        <ReviewItem
          label="Sibling AD history"
          value={displayTriState(form.familySibling)}
        />

        <ReviewItem
          label="Cardiovascular history"
          value={displayTriState(form.cardiovascular)}
        />
        <ReviewItem
          label="Endocrine history"
          value={displayTriState(form.endocrine)}
        />
        <ReviewItem
          label="Neurological history"
          value={displayTriState(form.neurological)}
        />
        <ReviewItem
          label="Head injury history"
          value={displayTriState(form.headInjury)}
        />
        <ReviewItem
          label="Psychiatric history"
          value={displayTriState(form.psychiatric)}
        />

        <ReviewItem
          full
          label="Clinical note"
          value={form.clinicalNote || "No clinical note entered"}
        />
      </div>
    </>
  );
}

function ReviewItem({ label, value, full = false }) {
  return (
    <div className={`na-review-item ${full ? "full" : ""}`}>
      <span>{label}</span>
      <strong>{value}</strong>
    </div>
  );
}

export default NewAnalysis;
