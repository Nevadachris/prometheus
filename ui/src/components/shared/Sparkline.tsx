/** Tiny inline SVG sparkline — used for goal valence history.
 *
 * Valence runs [-1, 1] and the interesting fact about a goal is which side of
 * zero it has been living on, so the zero line is drawn explicitly and the
 * stroke takes the colour of the trend rather than of the panel.
 */

interface SparklineProps {
  values: number[];
  width?: number;
  height?: number;
  min?: number;
  max?: number;
  color?: string;
  zeroLine?: boolean;
}

export function Sparkline({
  values,
  width = 96,
  height = 24,
  min = -1,
  max = 1,
  color = '#06b6d4',
  zeroLine = true,
}: SparklineProps) {
  if (values.length === 0) {
    return (
      <span className="text-[10px] text-text-muted font-mono" title="no outcomes yet">
        no valence yet
      </span>
    );
  }

  const span = max - min || 1;
  const y = (value: number) =>
    height - ((Math.min(max, Math.max(min, value)) - min) / span) * height;
  const x = (index: number) =>
    values.length === 1 ? width / 2 : (index / (values.length - 1)) * width;

  const points = values.map((value, index) => `${x(index).toFixed(1)},${y(value).toFixed(1)}`);
  const last = values[values.length - 1];

  return (
    <svg
      width={width}
      height={height}
      viewBox={`0 0 ${width} ${height}`}
      className="overflow-visible"
      role="img"
      aria-label={`valence trend, latest ${last.toFixed(2)}`}
    >
      {zeroLine && (
        <line
          x1={0}
          x2={width}
          y1={y(0)}
          y2={y(0)}
          stroke="currentColor"
          className="text-border-bright"
          strokeWidth={1}
          strokeDasharray="2 2"
        />
      )}
      <polyline
        points={points.join(' ')}
        fill="none"
        stroke={color}
        strokeWidth={1.5}
        strokeLinejoin="round"
        strokeLinecap="round"
      />
      <circle cx={x(values.length - 1)} cy={y(last)} r={2} fill={color} />
    </svg>
  );
}
