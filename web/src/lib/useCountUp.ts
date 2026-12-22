import { useEffect, useState } from "react";

const DURATION_MS = 900;

/** Animates from zero to `target` once; jumps straight there when motion is reduced. */
export function useCountUp(target: number): number {
  const [value, setValue] = useState(0);

  useEffect(() => {
    const duration = matchMedia("(prefers-reduced-motion: reduce)").matches ? 0 : DURATION_MS;
    const start = performance.now();
    let frame = 0;
    const tick = (now: number) => {
      const t = duration ? Math.min(1, (now - start) / duration) : 1;
      setValue(target * (1 - Math.pow(1 - t, 4)));
      if (t < 1) frame = requestAnimationFrame(tick);
    };
    frame = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(frame);
  }, [target]);

  return value;
}
