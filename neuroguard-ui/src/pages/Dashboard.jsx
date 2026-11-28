import { useState, useEffect, useRef } from "react";
import {
  Activity, Brain, FileText, ScanLine, ShieldCheck, ArrowUpRight,
  Clock3, Sparkles, Search, Bell, ChevronRight,
} from "lucide-react";
import { PieChart, Pie, Cell, ResponsiveContainer, Tooltip } from "recharts";

const stats = [
  { title: "Analyses This Week", value: null, change: "Weekly history not connected", icon: Clock3, tone: "deep" },
  { title: "Completed analyses", value: 342, change: "89.1% processed", icon: Brain, tone: "sage" },
  { title: "Assessments by Diagnosis", kind: "diagnosis", change: "Counts not yet connected", icon: Activity, tone: "deep" },
  { title: "Reports generated", value: 327, change: "+8 today", icon: FileText, tone: "mist" },
];

const agents = [
  ["MRI Agent", "MRI analysis"], ["Clinical Agent", "Clinical assessment"],
  ["Genetic / Risk Agent", "Risk analysis"], ["Clinical NLP Agent", "Text evidence"],
  ["Decision Agent", "Multimodal decision"], ["XAI Agent", "Feature explanation"],
  ["Grad-CAM", "MRI visual explanation"], ["Literature Agent", "Medical RAG"],
];

const recentCases = [
  { id: "DEMO_SUBJECT_002", result: "CN", confidence: 94.9, status: "Completed", time: "12 min ago" },
  { id: "DEMO_SUBJECT_003", result: "MCI", confidence: 63.7, status: "Completed", time: "31 min ago" },
  { id: "NG-2026-031", result: "MCI", confidence: 71.4, status: "Review", time: "1 hr ago" },
  { id: "NG-2026-029", result: "AD", confidence: 82.3, status: "Review", time: "1 hr ago" },
  { id: "NG-2026-030", result: "CN", confidence: 88.2, status: "Completed", time: "2 hrs ago" },
];

const diagnosisData = [
  { name: "Cognitively normal", value: 99, key: "cn" },
  { name: "Mild cognitive impairment", value: 194, key: "mci" },
  { name: "Alzheimer's disease", value: 91, key: "ad" },
];

const COLORS = { cn: "#B7CCAE", mci: "#79966F", ad: "#2F4A2B" };

function useCountUp(target, duration = 1400, delay = 300) {
  const [n, setN] = useState(0);
  useEffect(() => {
    let raf, start;
    const t = setTimeout(() => {
      const tick = (ts) => {
        start = start ?? ts;
        const p = Math.min((ts - start) / duration, 1);
        setN(Math.round(target * (1 - Math.pow(1 - p, 3))));
        if (p < 1) raf = requestAnimationFrame(tick);
      };
      raf = requestAnimationFrame(tick);
    }, delay);
    return () => { clearTimeout(t); cancelAnimationFrame(raf); };
  }, [target, duration, delay]);
  return n;
}

function Counter({ to, delay }) {
  return <>{useCountUp(to, 1400, delay)}</>;
}

function Dashboard({ onNewAnalysis }) {
  const [filter, setFilter] = useState("all");
  const [ready, setReady] = useState(false);
  const tabs = ["all", "completed", "review"];
  const idx = tabs.indexOf(filter);
  const mounted = useRef(false);

  useEffect(() => { mounted.current = true; setReady(true); }, []);

  const filteredCases = recentCases.filter((c) =>
    filter === "all" ? true : filter === "completed" ? c.status === "Completed" : c.status === "Review"
  );

  return (
    <div className="ng">
      <style>{`
        @import url('https://fonts.googleapis.com/css2?family=Fraunces:opsz,wght@9..144,500;9..144,600&family=DM+Sans:wght@400;500;600;700&family=DM+Mono:wght@400;500&display=swap');
        .ng{--bg:#F3F6F0;--surface:#fff;--soft:#DFE8D9;--soft2:#EDF2E9;--border:#D5DFCF;--ink:#1E2A1B;--ink2:#53624E;--ink3:#8A9985;--sage:#79966F;--sage-d:#5E7A55;--deep:#27371F;
          font-family:'DM Sans',system-ui,sans-serif;background:var(--bg);color:var(--ink);min-height:100vh;box-sizing:border-box;
          padding:28px clamp(16px,4vw,48px) 64px;position:relative;overflow:hidden}
        .ng *{box-sizing:border-box}
        .ng::before{content:"";position:absolute;width:520px;height:520px;right:-160px;top:-160px;border-radius:50%;
          background:radial-gradient(circle,var(--soft),transparent 68%);animation:ngDrift 18s ease-in-out infinite alternate;pointer-events:none}
        .ng>*{position:relative}
        .ng h1,.ng h2,.ng h3{font-family:'Fraunces',Georgia,serif;margin:0;font-weight:600;letter-spacing:-.01em}
        .mono{font-family:'DM Mono',monospace}
        @keyframes ngDrift{to{transform:translate(-60px,50px) scale(1.15)}}
        @keyframes ngRise{from{opacity:0;transform:translateY(18px)}to{opacity:1;transform:none}}
        @keyframes ngSpin{to{transform:rotate(360deg)}}
        @keyframes ngSpinR{to{transform:rotate(-360deg)}}
        @keyframes ngPulse{0%{box-shadow:0 0 0 0 rgba(121,150,111,.55)}100%{box-shadow:0 0 0 9px rgba(121,150,111,0)}}
        @keyframes ngGrow{from{width:0}}
        @keyframes ngRing{0%,86%,100%{transform:rotate(0)}89%{transform:rotate(14deg)}92%{transform:rotate(-12deg)}95%{transform:rotate(8deg)}98%{transform:rotate(-4deg)}}
        @keyframes ngFloat{0%,100%{transform:translateY(0)}50%{transform:translateY(-7px)}}
        @keyframes ngShine{to{transform:translateX(260%)}}
        @keyframes ngRow{from{opacity:0;transform:translateX(-14px)}to{opacity:1;transform:none}}
        @keyframes ngSweep{from{transform:scaleX(0)}to{transform:scaleX(1)}}

        .rise{opacity:0;animation:ngRise .7s cubic-bezier(.2,.7,.2,1) forwards;animation-delay:var(--d,0s)}

        .topbar{display:flex;align-items:center;justify-content:space-between;gap:16px;flex-wrap:wrap;padding-bottom:22px;margin-bottom:26px;position:relative}
        .topbar::after{content:"";position:absolute;left:0;right:0;bottom:0;height:1px;background:var(--border);transform-origin:left;animation:ngSweep 1.2s .2s cubic-bezier(.2,.7,.2,1) both}
        .brand{display:flex;align-items:center;gap:11px}
        .mark{width:38px;height:38px;border-radius:11px;background:var(--sage);color:#fff;display:grid;place-items:center;animation:ngPulse 2.8s infinite}
        .mark svg{animation:ngFloat 3.5s ease-in-out infinite}
        .brand-name{font-family:'Fraunces',serif;font-weight:600;font-size:18px}
        .brand-sub{font-size:12px;color:var(--ink3)}
        .right{display:flex;align-items:center;gap:12px}
        .search{display:flex;align-items:center;gap:8px;background:var(--surface);border:1px solid var(--border);border-radius:11px;padding:9px 14px;color:var(--ink3);font-size:13px;width:240px;transition:width .35s,border-color .25s,box-shadow .25s;cursor:text}
        .search:hover{width:310px;border-color:var(--sage);box-shadow:0 0 0 4px var(--soft)}
        .ibtn{width:40px;height:40px;border-radius:11px;border:1px solid var(--border);background:var(--surface);display:grid;place-items:center;color:var(--ink2);position:relative;cursor:pointer;transition:background .2s,transform .2s}
        .ibtn:hover{background:var(--soft);transform:translateY(-2px)}
        .ibtn svg{animation:ngRing 6s 2s infinite;transform-origin:50% 10%}
        .ibtn .dot{position:absolute;top:8px;right:9px;width:8px;height:8px;border-radius:50%;background:var(--sage);border:2px solid var(--surface);animation:ngPulse 2s infinite}
        .avatar{width:40px;height:40px;border-radius:11px;background:var(--soft);color:var(--sage-d);font-weight:700;font-size:13px;display:grid;place-items:center;transition:background .2s,color .2s}
        .avatar:hover{background:var(--sage);color:#fff}

        .hero{position:relative;overflow:hidden;display:flex;align-items:flex-end;justify-content:space-between;gap:24px;flex-wrap:wrap;background:linear-gradient(135deg,#27371F,#3A5030 60%,#4B6640);border-radius:22px;padding:34px 36px;margin-bottom:22px;isolation:isolate}
        .hero>*{position:relative;z-index:1}
        .orb{position:absolute!important;z-index:0!important;border-radius:50%;border:1px dashed rgba(223,232,217,.28);pointer-events:none}
        .orb.a{width:340px;height:340px;right:-70px;top:-120px;animation:ngSpin 40s linear infinite}
        .orb.b{width:210px;height:210px;right:40px;top:-40px;border-style:solid;border-color:rgba(223,232,217,.16);animation:ngSpinR 28s linear infinite}
        .orb.b::after,.orb.a::after{content:"";position:absolute;top:-5px;left:50%;width:10px;height:10px;border-radius:50%;background:#DFE8D9;box-shadow:0 0 14px #DFE8D9}
        .chip{display:inline-flex;align-items:center;gap:7px;font-size:12px;font-weight:600;color:var(--soft);background:rgba(223,232,217,.12);padding:6px 12px;border-radius:100px;margin-bottom:16px}
        .chip svg{animation:ngSpin 6s linear infinite}
        .hero h1{font-size:clamp(28px,3.6vw,40px);color:#fff}
        .hero h1 em{font-style:italic;color:var(--soft)}
        .hero p{margin:12px 0 0;color:#C3D1BC;font-size:15px;max-width:520px;line-height:1.6}
        .cta{position:relative;overflow:hidden;display:inline-flex;align-items:center;gap:9px;background:var(--soft);color:var(--deep);border:none;padding:14px 22px;border-radius:13px;font:600 14px 'DM Sans',sans-serif;cursor:pointer;white-space:nowrap;transition:transform .25s,box-shadow .25s}
        .cta::after{content:"";position:absolute;top:0;left:-60%;width:40%;height:100%;background:linear-gradient(90deg,transparent,rgba(255,255,255,.7),transparent);transform:skewX(-20deg);animation:ngShine 3.6s 1.5s infinite}
        .cta:hover{transform:translateY(-3px);box-shadow:0 10px 24px rgba(0,0,0,.28)}
        .cta:active{transform:scale(.97)}
        .cta .arr{transition:transform .25s}
        .cta:hover .arr{transform:translate(3px,-3px)}

        .grid4{display:grid;grid-template-columns:repeat(4,1fr);gap:16px;margin-bottom:22px}
        .card{background:var(--surface);border:1px solid var(--border);border-radius:18px;transition:transform .3s,box-shadow .3s,border-color .3s}
        .stat{padding:20px;display:flex;flex-direction:column;gap:16px;position:relative;overflow:hidden}
        .stat::before{content:"";position:absolute;left:0;top:0;height:3px;width:100%;background:var(--sage);transform:scaleX(0);transform-origin:left;transition:transform .4s}
        .stat:hover{transform:translateY(-5px);box-shadow:0 14px 30px rgba(94,122,85,.18);border-color:var(--sage)}
        .stat:hover::before{transform:scaleX(1)}
        .sicon{width:42px;height:42px;border-radius:12px;display:grid;place-items:center;color:#fff;transition:transform .4s}
        .stat:hover .sicon{transform:rotate(-8deg) scale(1.1)}
        .sicon.deep{background:var(--deep)}.sicon.sage{background:var(--sage)}.sicon.mist{background:#A3BA99}.sicon.alert{background:#C98A4B}
        .stat .lbl{margin:0;font-size:13px;color:var(--ink2);font-weight:500}
        .stat h2{font-size:34px;margin-top:2px}
        .stat .chg{font-size:12.5px;color:var(--sage-d);font-family:'DM Mono',monospace}
        .stat .dx-mini{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:7px;margin-top:14px}
        .stat .dx-item{display:flex;flex-direction:column;align-items:center;gap:3px;min-width:0;padding:8px 5px;background:var(--soft2);border:1px solid var(--border);border-radius:10px}
        .stat .dx-item strong{font:600 12px 'DM Sans',sans-serif;color:var(--ink2)}
        .stat .dx-item span{font:600 21px 'Fraunces',Georgia,serif;color:var(--ink3);line-height:1.2}
        .stat .dx-placeholder{color:var(--ink3)}

        .main{display:grid;grid-template-columns:1.65fr 1fr;gap:16px;margin-bottom:16px;align-items:start}
        .lower{display:grid;grid-template-columns:1.65fr 1fr;gap:16px}
        .panel{padding:22px 24px 24px}
        .panel:hover{box-shadow:0 10px 28px rgba(94,122,85,.1)}
        .ph{display:flex;align-items:center;justify-content:space-between;gap:12px;margin-bottom:18px;flex-wrap:wrap}
        .ph h3{font-size:20px}
        .ph small{display:block;font-size:12.5px;color:var(--ink3);margin-bottom:3px}

        .tabs{position:relative;display:grid;grid-template-columns:repeat(3,1fr);background:var(--soft2);border-radius:11px;padding:3px;width:252px}
        .tabs i{position:absolute;top:3px;bottom:3px;left:3px;width:calc((100% - 6px)/3);background:var(--surface);border-radius:8px;box-shadow:0 1px 4px rgba(39,55,31,.15);transition:transform .35s cubic-bezier(.3,1.3,.5,1)}
        .tab{position:relative;z-index:1;border:none;background:none;padding:7px 0;font:600 12.5px 'DM Sans',sans-serif;color:var(--ink2);cursor:pointer;transition:color .2s}
        .tab.on{color:var(--deep)}

        .row{display:grid;grid-template-columns:1.6fr .7fr 1.3fr 1fr 1fr;align-items:center;gap:10px;padding:13px 8px;border-bottom:1px solid var(--soft2);border-radius:10px;transition:background .2s}
        .row.item{opacity:0;animation:ngRow .5s cubic-bezier(.2,.7,.2,1) forwards;animation-delay:calc(var(--i)*70ms)}
        .row.item:hover{background:var(--soft2)}
        .row:last-child{border-bottom:none}
        .row.head span{font-size:12px;font-weight:600;color:var(--ink3)}
        .pid{display:flex;align-items:center;gap:10px;font-family:'DM Mono',monospace;font-size:13px;font-weight:500}
        .mini{width:28px;height:28px;border-radius:8px;background:var(--soft);color:var(--sage-d);display:grid;place-items:center;flex-shrink:0;transition:transform .3s,background .3s}
        .row.item:hover .mini{background:var(--sage);color:#fff;transform:rotate(-10deg) scale(1.1)}
        .badge{display:inline-flex;width:fit-content;padding:3px 10px;border-radius:100px;font:500 12px 'DM Mono',monospace}
        .badge.cn{background:#E8F0E3;color:#4D6A44}.badge.mci{background:var(--soft);color:#3F5A37}.badge.ad{background:var(--deep);color:#DFE8D9}
        .conf{display:flex;align-items:center;gap:9px}
        .track{flex:1;height:6px;border-radius:4px;background:var(--soft2);overflow:hidden;min-width:40px}
        .fill{height:100%;border-radius:4px;animation:ngGrow 1.1s cubic-bezier(.2,.7,.2,1) both;animation-delay:calc(var(--i)*70ms + .25s)}
        .cv{font:500 12.5px 'DM Mono',monospace;min-width:42px;text-align:right}
        .pill{display:inline-flex;width:fit-content;align-items:center;gap:6px;padding:4px 11px;border-radius:100px;font-size:12px;font-weight:600}
        .pill.complete{background:#E8F0E3;color:#4D6A44}.pill.review{background:#F6E9D6;color:#9A6420}
        .pill .d{width:6px;height:6px;border-radius:50%;background:currentColor}
        .pill.review .d{animation:ngPulse 1.6s infinite}
        .time{display:flex;align-items:center;gap:5px;font-size:12.5px;color:var(--ink3)}

        .chart{position:relative}
        .center{position:absolute;inset:0;display:grid;place-content:center;text-align:center;pointer-events:none}
        .center strong{font:600 32px 'Fraunces',serif}
        .center span{font-size:12px;color:var(--ink3)}
        .legend{margin-top:14px;display:flex;flex-direction:column;gap:4px}
        .li{display:flex;align-items:center;justify-content:space-between;font-size:13.5px;padding:8px 10px;border-radius:10px;transition:background .2s,transform .2s;cursor:default}
        .li:hover{background:var(--soft2);transform:translateX(4px)}
        .li div{display:flex;align-items:center;gap:10px;color:var(--ink2)}
        .ld{width:10px;height:10px;border-radius:3px}
        .li strong{font-family:'DM Mono',monospace;font-weight:500}

        .online{display:inline-flex;align-items:center;gap:8px;font-size:12.5px;font-weight:600;color:var(--sage-d);background:var(--soft);padding:7px 13px;border-radius:100px}
        .online i,.ast i{width:7px;height:7px;border-radius:50%;background:var(--sage);animation:ngPulse 2s infinite}
        .agents{display:grid;grid-template-columns:repeat(2,1fr);gap:10px}
        .agent{display:flex;align-items:center;gap:12px;padding:13px 14px;border:1px solid var(--border);border-radius:13px;opacity:0;animation:ngRise .55s cubic-bezier(.2,.7,.2,1) forwards;animation-delay:calc(.9s + var(--i)*60ms);transition:transform .25s,border-color .25s,background .25s,box-shadow .25s}
        .agent:hover{transform:translateY(-3px);border-color:var(--sage);background:var(--soft2);box-shadow:0 8px 18px rgba(94,122,85,.14)}
        .aicon{width:34px;height:34px;border-radius:10px;background:var(--soft);color:var(--sage-d);display:grid;place-items:center;flex-shrink:0;transition:background .25s,color .25s}
        .agent:hover .aicon{background:var(--sage);color:#fff}
        .agent:hover .aicon svg{animation:ngFloat .8s ease-in-out infinite}
        .agent>div:nth-child(2){flex:1;min-width:0}
        .agent strong{display:block;font-size:13.5px;font-weight:600}
        .agent span.s{font-size:12px;color:var(--ink3)}
        .ast{display:flex;align-items:center;gap:6px;font-size:12px;font-weight:600;color:var(--sage-d)}

        .review{padding:24px;display:flex;flex-direction:column;background:linear-gradient(160deg,#fff,var(--soft2))}
        .review:hover{transform:translateY(-4px);box-shadow:0 16px 34px rgba(94,122,85,.2)}
        .ricon{width:48px;height:48px;border-radius:14px;background:var(--sage);color:#fff;display:grid;place-items:center;margin-bottom:14px;animation:ngPulse 2.6s infinite}
        .review small{font-size:12.5px;color:var(--ink3)}
        .review h3{margin:4px 0 8px;font-size:20px}
        .review p{margin:0 0 18px;font-size:14px;color:var(--ink2);line-height:1.65}
        .rnum{display:flex;align-items:baseline;gap:9px;margin-bottom:18px;padding-top:15px;border-top:1px solid var(--border)}
        .rnum strong{font:600 38px 'Fraunces',serif;color:var(--sage-d)}
        .rnum span{font-size:13px;color:var(--ink3)}
        .sbtn{display:inline-flex;align-items:center;justify-content:center;gap:8px;background:var(--deep);color:#fff;border:none;padding:13px 16px;border-radius:12px;font:600 14px 'DM Sans',sans-serif;cursor:pointer;transition:background .25s,transform .2s}
        .sbtn:hover{background:var(--sage-d)}
        .sbtn:active{transform:scale(.97)}
        .sbtn svg{transition:transform .25s}
        .sbtn:hover svg{transform:translateX(5px)}

        .ng :focus-visible{outline:2px solid var(--sage);outline-offset:2px}

        @media(max-width:980px){.grid4{grid-template-columns:repeat(2,1fr)}.main,.lower{grid-template-columns:1fr}}
        @media(max-width:620px){.grid4,.agents{grid-template-columns:1fr}.row{grid-template-columns:1.4fr .7fr 1fr}
          .row>:nth-child(4),.row>:nth-child(5){display:none}.search{display:none}.hero{padding:26px 22px}}
        @media(prefers-reduced-motion:reduce){.ng *,.ng *::before,.ng *::after{animation-duration:.01ms!important;animation-delay:0s!important;animation-iteration-count:1!important;transition-duration:.01ms!important}
          .ng .rise,.ng .row.item,.ng .agent{opacity:1}}
      `}</style>

      <header className="topbar rise">
        <div className="brand">
          <div className="mark"><Brain size={19} /></div>
          <div>
            <div className="brand-name">NeuroGuard AI</div>
            <div className="brand-sub">Clinical workstation</div>
          </div>
        </div>
        <div className="right">
          <div className="search"><Search size={15} />Search patient ID, case, report...</div>
          <button className="ibtn" aria-label="Notifications"><Bell size={17} /><span className="dot" /></button>
          <div className="avatar">DR</div>
        </div>
      </header>

      <section className="hero rise" style={{ "--d": ".1s" }}>
        <span className="orb a" /><span className="orb b" />
        <div>
          <div className="chip"><Sparkles size={13} />Multimodal clinical intelligence</div>
          <h1>Welcome back, <em>Doctor</em></h1>
          <p>
            Explainable multi-agent intelligence for early dementia assessment, combining MRI,
            clinical, genetic and contextual evidence into one confident decision.
          </p>
        </div>
        <button className="cta" onClick={onNewAnalysis}>
          <ScanLine size={17} />New patient analysis<ArrowUpRight className="arr" size={16} />
        </button>
      </section>

      <section className="grid4">
        {stats.map((s, i) => {
          const Icon = s.icon;
          return (
            <div className="card stat rise" key={s.title} style={{ "--d": `${0.25 + i * 0.09}s` }}>
              <div className={`sicon ${s.tone}`}><Icon size={20} /></div>
              <div>
                <p className="lbl">{s.title}</p>
                {s.kind === "diagnosis" ? (
                  <div className="dx-mini" aria-label="Diagnosis counts are not yet connected to analysis history">
                    {["CN", "MCI", "AD"].map((label) => (
                      <div className="dx-item" key={label}>
                        <strong>{label}</strong>
                        <span aria-label="Not available">—</span>
                      </div>
                    ))}
                  </div>
                ) : (
                  <h2 className={s.value === null ? "dx-placeholder" : ""}>
                    {s.value === null ? "—" : <Counter to={s.value} delay={450 + i * 90} />}
                  </h2>
                )}
              </div>
              <span className="chg">{s.change}</span>
            </div>
          );
        })}
      </section>

      <section className="main">
        <div className="card panel rise" style={{ "--d": ".55s" }}>
          <div className="ph">
            <div><small>Clinical workspace</small><h3>Recent analyses</h3></div>
            <div className="tabs" role="tablist">
              <i style={{ transform: `translateX(${idx * 100}%)` }} />
              {tabs.map((k) => (
                <button key={k} role="tab" aria-selected={filter === k}
                  className={`tab ${filter === k ? "on" : ""}`} onClick={() => setFilter(k)}>
                  {k[0].toUpperCase() + k.slice(1)}
                </button>
              ))}
            </div>
          </div>

          <div>
            <div className="row head">
              <span>Patient ID</span><span>Result</span><span>Confidence</span><span>Status</span><span>Time</span>
            </div>
            {filteredCases.map((c, i) => (
              <div className="row item" key={filter + c.id} style={{ "--i": i }}>
                <div className="pid"><div className="mini"><Brain size={14} /></div>{c.id}</div>
                <span className={`badge ${c.result.toLowerCase()}`}>{c.result}</span>
                <div className="conf">
                  <div className="track">
                    <div className="fill" style={{ width: `${c.confidence}%`, background: COLORS[c.result.toLowerCase()], "--i": i }} />
                  </div>
                  <span className="cv">{c.confidence}%</span>
                </div>
                <span className={`pill ${c.status === "Review" ? "review" : "complete"}`}>
                  <span className="d" />{c.status}
                </span>
                <span className="time"><Clock3 size={13} />{c.time}</span>
              </div>
            ))}
          </div>
        </div>

        <div className="card panel rise" style={{ "--d": ".65s" }}>
          <div className="ph">
            <div><small>Patient cohort</small><h3>Diagnosis distribution</h3></div>
          </div>
          <div className="chart">
            <ResponsiveContainer width="100%" height={220}>
              <PieChart>
                <Pie data={diagnosisData} dataKey="value" innerRadius={68} outerRadius={92} paddingAngle={5}
                  stroke="none" startAngle={90} endAngle={-270} isAnimationActive={ready}
                  animationBegin={500} animationDuration={1500} animationEasing="ease-out">
                  {diagnosisData.map((d) => <Cell key={d.key} fill={COLORS[d.key]} />)}
                </Pie>
                <Tooltip contentStyle={{ background: "#fff", border: "1px solid #D5DFCF", borderRadius: 10, fontSize: 13, color: "#1E2A1B" }} />
              </PieChart>
            </ResponsiveContainer>
            <div className="center">
              <strong><Counter to={384} delay={600} /></strong>
              <span>Patients</span>
            </div>
          </div>
          <div className="legend">
            {diagnosisData.map((d) => (
              <div className="li" key={d.key}>
                <div><span className="ld" style={{ background: COLORS[d.key] }} />{d.name}</div>
                <strong><Counter to={d.value} delay={700} /></strong>
              </div>
            ))}
          </div>
        </div>
      </section>

      <section className="lower">
        <div className="card panel rise" style={{ "--d": ".75s" }}>
          <div className="ph">
            <div><small>System intelligence</small><h3>NeuroGuard agent network</h3></div>
            <span className="online"><i />All systems operational</span>
          </div>
          <div className="agents">
            {agents.map(([name, model], i) => (
              <div className="agent" key={name} style={{ "--i": i }}>
                <div className="aicon"><Activity size={16} /></div>
                <div><strong>{name}</strong><span className="s">{model}</span></div>
                <div className="ast"><i />Online</div>
              </div>
            ))}
          </div>
        </div>

        <div className="card review rise" style={{ "--d": ".85s" }}>
          <div className="ricon"><ShieldCheck size={23} /></div>
          <small>Safety layer</small>
          <h3>Clinical review queue</h3>
          <p>
            Cases with modality disagreement or uncertain predictions are automatically escalated
            for human review before a report is finalized.
          </p>
          <div className="rnum">
            <strong><Counter to={18} delay={900} /></strong>
            <span>cases awaiting review</span>
          </div>
          <button className="sbtn">Open review queue<ChevronRight size={16} /></button>
        </div>
      </section>
    </div>
  );
}

export default Dashboard;