interface Props {
  label: string;
  value: string;
  unit?: string;
  note?: string;
}

export function Stat({ label, value, unit, note }: Props) {
  return (
    <div className="card stat">
      <span className="stat-label">{label}</span>
      <span className="stat-value">
        {value}
        {unit && <span className="stat-unit">{unit}</span>}
      </span>
      {note && <span className="stat-note">{note}</span>}
    </div>
  );
}

export function CheckBadge({ check }: { check: "PASS" | "FAIL" }) {
  return (
    <span className={check === "PASS" ? "badge badge-pass" : "badge badge-fail"}>
      <span aria-hidden="true">{check === "PASS" ? "\u2713" : "\u2715"}</span>
      {check}
    </span>
  );
}
