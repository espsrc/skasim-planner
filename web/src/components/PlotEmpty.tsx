/** Covers a plot that has no data for the current plan: says why, and hides whatever its canvas
 * still holds from an earlier plan. The parent must be positioned. */
export function PlotEmpty({ note }: { note: string }) {
  return <div className="plot-empty">{note}</div>;
}
