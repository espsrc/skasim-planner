import { useState } from "react";

/** Characters SKASim does not accept in the name of an imaging pass (it is used in file names). */
const REFUSED = /[\s/\\:*?"<>|]/;

/** Name of the active imaging pass: applied with Enter or on leaving the field. */
export function PassNameInput({ tag, others, onRename }: {
  tag: string;
  others: string[];
  onRename: (name: string) => void;
}) {
  const [draft, setDraft] = useState<string | null>(null);
  const name = (draft ?? tag).trim();
  const problem = !name
    ? "The pass needs a name."
    : REFUSED.test(name)
      ? "No spaces or any of / \\ : * ? \" < > | in the name: it is used in file names."
      : others.includes(name)
        ? `There is already a pass “${name}”.`
        : null;
  const commit = () => {
    if (draft == null || problem) return;
    setDraft(null);
    if (name !== tag) onRename(name);
  };
  return (
    <>
      <input
        type="text"
        data-field="pass_name"
        aria-label="Name of the imaging pass"
        aria-invalid={problem != null}
        value={draft ?? tag}
        onChange={(e) => setDraft(e.target.value)}
        onBlur={commit}
        onKeyDown={(e) => {
          if (e.key === "Enter") commit();
          if (e.key === "Escape") setDraft(null);
        }}
      />
      {problem && <span className="field-problem" role="alert">{problem}</span>}
    </>
  );
}
