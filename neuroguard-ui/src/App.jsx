import { useState } from "react";

import Dashboard from "./pages/Dashboard";
import NewAnalysis from "./pages/NewAnalysis";
import AnalysisResults from "./pages/AnalysisResults";

function App() {
  const [currentPage, setCurrentPage] = useState("dashboard");
  const [analysisResult, setAnalysisResult] = useState(null);

  const openDashboard = () => {
    setCurrentPage("dashboard");

    window.scrollTo({
      top: 0,
      behavior: "smooth",
    });
  };

  const openNewAnalysis = () => {
    setCurrentPage("new-analysis");

    window.scrollTo({
      top: 0,
      behavior: "smooth",
    });
  };

  const openResults = (result) => {
    setAnalysisResult(result);
    setCurrentPage("results");

    window.scrollTo({
      top: 0,
      behavior: "smooth",
    });
  };

  return (
    <>
      {currentPage === "dashboard" && (
        <Dashboard onNewAnalysis={openNewAnalysis} />
      )}

      {currentPage === "new-analysis" && (
        <NewAnalysis
          onBack={openDashboard}
          onRunAnalysis={openResults}
        />
      )}

      {currentPage === "results" && (
        <AnalysisResults
          apiResult={analysisResult}
          onBack={openNewAnalysis}
          onDashboard={openDashboard}
        />
      )}
    </>
  );
}

export default App;