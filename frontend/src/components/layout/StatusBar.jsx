export default function StatusBar({ children }) {
  return (
    <header className="topbar">
      <div className="brand">
        <span className="logo" aria-hidden="true" />
        <div className="brand-text">
          <span className="brand-title">Real-Time Adaptive Fraud Detector</span>
          <span className="brand-sub">XGBoost · HistGradientBoosting · ExtraTrees + adaptive weighting</span>
        </div>
      </div>
      {children}
    </header>
  );
}
