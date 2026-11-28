import { motion } from "framer-motion";
import {
  Activity,
  Brain,
  FileText,
  ScanLine,
  ShieldCheck,
  Users,
  ArrowUpRight,
  Clock3,
  CircleAlert,
  Sparkles,
} from "lucide-react";
import {
  PieChart,
  Pie,
  Cell,
  ResponsiveContainer,
  Tooltip,
} from "recharts";

const stats = [
  {
    title: "Total Patients",
    value: "384",
    change: "+12 this month",
    icon: Users,
  },
  {
    title: "Completed Analyses",
    value: "342",
    change: "89.1% processed",
    icon: Brain,
  },
  {
    title: "Review Required",
    value: "18",
    change: "Needs attention",
    icon: CircleAlert,
  },
  {
    title: "Reports Generated",
    value: "327",
    change: "+8 today",
    icon: FileText,
  },
];

const agents = [
  ["MRI Agent", "Gradient Boosting", "Online"],
  ["Clinical Agent", "RBF SVM", "Online"],
  ["Genetic / Risk Agent", "Risk Analysis", "Online"],
  ["Clinical NLP Agent", "Text Evidence", "Online"],
  ["Decision Agent", "Multimodal Policy", "Online"],
  ["XAI Agent", "Feature Explanation", "Online"],
  ["Grad-CAM", "Visual MRI XAI", "Online"],
  ["Literature Agent", "Medical RAG", "Online"],
];

const recentCases = [
  {
    id: "DEMO_SUBJECT_002",
    result: "CN",
    confidence: "94.9%",
    status: "Completed",
    time: "12 min ago",
  },
  {
    id: "DEMO_SUBJECT_003",
    result: "MCI",
    confidence: "63.7%",
    status: "Completed",
    time: "31 min ago",
  },
  {
    id: "NG-2026-031",
    result: "MCI",
    confidence: "71.4%",
    status: "Review",
    time: "1 hr ago",
  },
  {
    id: "NG-2026-030",
    result: "CN",
    confidence: "88.2%",
    status: "Completed",
    time: "2 hrs ago",
  },
];

const diagnosisData = [
  { name: "Cognitively Normal", value: 99 },
  { name: "Mild Cognitive Impairment", value: 194 },
  { name: "Alzheimer's Disease", value: 91 },
];

const COLORS = ["#31d6c4", "#7c72ff", "#ff718b"];

function Dashboard() {
  return (
    <div className="dashboard-page">
      <section className="hero-section">
        <div>
          <div className="eyebrow">
            <Sparkles size={15} />
            MULTIMODAL CLINICAL INTELLIGENCE
          </div>

          <h1>
            Welcome to <span>NeuroGuard AI</span>
          </h1>

          <p>
            Explainable multi-agent intelligence for early dementia
            assessment using MRI, clinical, genetic and contextual evidence.
          </p>
        </div>

        <motion.button
          className="primary-button"
          whileHover={{ scale: 1.03 }}
          whileTap={{ scale: 0.97 }}
        >
          <ScanLine size={19} />
          New Patient Analysis
          <ArrowUpRight size={17} />
        </motion.button>
      </section>

      <section className="stats-grid">
        {stats.map((stat, index) => {
          const Icon = stat.icon;

          return (
            <motion.div
              className="glass-card stat-card"
              key={stat.title}
              initial={{ opacity: 0, y: 18 }}
              animate={{ opacity: 1, y: 0 }}
              transition={{ delay: index * 0.08 }}
            >
              <div className="stat-icon">
                <Icon size={21} />
              </div>

              <div className="stat-copy">
                <p>{stat.title}</p>
                <h2>{stat.value}</h2>
                <span>{stat.change}</span>
              </div>
            </motion.div>
          );
        })}
      </section>

      <section className="main-grid">
        <div className="glass-card recent-panel">
          <div className="panel-heading">
            <div>
              <span className="section-kicker">CLINICAL WORKSPACE</span>
              <h3>Recent Analyses</h3>
            </div>

            <button className="text-button">
              View all
              <ArrowUpRight size={15} />
            </button>
          </div>

          <div className="case-table">
            <div className="case-row case-header">
              <span>Patient ID</span>
              <span>Prediction</span>
              <span>Confidence</span>
              <span>Status</span>
              <span>Time</span>
            </div>

            {recentCases.map((item) => (
              <div className="case-row" key={item.id}>
                <div className="patient-id">
                  <div className="mini-brain">
                    <Brain size={16} />
                  </div>
                  {item.id}
                </div>

                <span className={`diagnosis diagnosis-${item.result.toLowerCase()}`}>
                  {item.result}
                </span>

                <strong>{item.confidence}</strong>

                <span
                  className={
                    item.status === "Review"
                      ? "status-pill review"
                      : "status-pill complete"
                  }
                >
                  {item.status}
                </span>

                <span className="muted table-time">
                  <Clock3 size={14} />
                  {item.time}
                </span>
              </div>
            ))}
          </div>
        </div>

        <div className="glass-card diagnosis-panel">
          <div className="panel-heading">
            <div>
              <span className="section-kicker">PATIENT COHORT</span>
              <h3>Diagnosis Distribution</h3>
            </div>
          </div>

          <div className="chart-container">
            <ResponsiveContainer width="100%" height={210}>
              <PieChart>
                <Pie
                  data={diagnosisData}
                  dataKey="value"
                  innerRadius={65}
                  outerRadius={88}
                  paddingAngle={5}
                  stroke="none"
                >
                  {diagnosisData.map((entry, index) => (
                    <Cell
                      key={entry.name}
                      fill={COLORS[index % COLORS.length]}
                    />
                  ))}
                </Pie>

                <Tooltip
                  contentStyle={{
                    background: "#111b30",
                    border: "1px solid rgba(255,255,255,.1)",
                    borderRadius: "12px",
                    color: "#fff",
                  }}
                />
              </PieChart>
            </ResponsiveContainer>

            <div className="chart-center">
              <strong>384</strong>
              <span>Patients</span>
            </div>
          </div>

          <div className="legend-list">
            {diagnosisData.map((item, index) => (
              <div className="legend-item" key={item.name}>
                <div>
                  <span
                    className="legend-dot"
                    style={{ background: COLORS[index] }}
                  />
                  <span>{item.name}</span>
                </div>

                <strong>{item.value}</strong>
              </div>
            ))}
          </div>
        </div>
      </section>

      <section className="lower-grid">
        <div className="glass-card agents-panel">
          <div className="panel-heading">
            <div>
              <span className="section-kicker">SYSTEM INTELLIGENCE</span>
              <h3>NeuroGuard Agent Network</h3>
            </div>

            <span className="network-online">
              <span />
              All systems operational
            </span>
          </div>

          <div className="agent-grid">
            {agents.map(([name, model, status]) => (
              <div className="agent-card" key={name}>
                <div className="agent-icon">
                  <Activity size={17} />
                </div>

                <div>
                  <strong>{name}</strong>
                  <span>{model}</span>
                </div>

                <div className="agent-status">
                  <span />
                  {status}
                </div>
              </div>
            ))}
          </div>
        </div>

        <div className="glass-card review-card">
          <div className="review-icon">
            <ShieldCheck size={29} />
          </div>

          <span className="section-kicker">SAFETY LAYER</span>

          <h3>Clinical Review Queue</h3>

          <p>
            Cases with modality disagreement or uncertain predictions are
            automatically escalated for human review.
          </p>

          <div className="review-number">
            <strong>18</strong>
            <span>cases awaiting review</span>
          </div>

          <button className="secondary-button">
            Open Review Queue
            <ArrowUpRight size={16} />
          </button>
        </div>
      </section>
    </div>
  );
}

export default Dashboard;