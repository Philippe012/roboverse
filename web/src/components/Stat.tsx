import { formatNumber } from "../lib/results";
import { useCountUp } from "../lib/useCountUp";

interface Props {
  label: string;
  value: number | null;
  digits?: number;
  unit?: string;
  note?: string;
  accent?: boolean;
}

export function Stat({ label, value, digits = 0, unit, note, accent }: Props) {
  const shown = useCountUp(value ?? 0);
  return (
    <div className={accent ? "stat stat-accent" : "stat"}>
      <span className="label">{label}</span>
      <span className="stat-value">
        {value === null ? "—" : formatNumber(shown, digits)}
        {unit && value !== null && <span className="stat-unit">{unit}</span>}
      </span>
      {note && <span className="stat-note">{note}</span>}
    </div>
  );
}

export function CheckBadge({ check }: { check: "PASS" | "FAIL" }) {
  return (
    <span className={check === "PASS" ? "badge badge-pass" : "badge badge-fail"}>{check}</span>
  );
}
