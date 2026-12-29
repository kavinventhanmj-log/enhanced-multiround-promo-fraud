import { useMemo } from 'react';

export default function Sparkline({ values = [], color = '#e4a853' }) {
  const { areaD, lineD } = useMemo(() => {
    if (!values.length) return { areaD: '', lineD: '' };
    const W = 200;
    const H = 34;
    const max = Math.max(1, ...values);
    const n = values.length;
    let d = '';
    values.forEach((v, i) => {
      const x = n === 1 ? W / 2 : (i * W) / (n - 1);
      const y = H - (v / max) * (H - 3) - 1;
      d += `${i === 0 ? 'M' : 'L'}${x.toFixed(1)} ${y.toFixed(1)} `;
    });
    const areaD = values.length ? `${d}L${W} ${H} L0 ${H} Z` : '';
    return { areaD, lineD: d };
  }, [values]);

  if (!lineD) {
    return (
      <svg className="src-spark" viewBox="0 0 200 34" preserveAspectRatio="none">
        <text x="100" y="20" textAnchor="middle" fill="#8d97a4" fontSize="10" fontFamily="var(--mono)">no data yet</text>
      </svg>
    );
  }

  return (
    <svg className="src-spark" viewBox="0 0 200 34" preserveAspectRatio="none">
      <path d={areaD} fill={color} opacity="0.12" />
      <path d={lineD} fill="none" stroke={color} strokeWidth="1.8" vectorEffect="non-scaling-stroke" />
    </svg>
  );
}
