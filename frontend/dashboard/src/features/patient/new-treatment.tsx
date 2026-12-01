import type { NewTreatment } from "@/lib/api";

/** The summary's New treatment reasonable section, read-only: Yes or No, the date it describes, and its reason. */
export function NewTreatmentNote({ value }: { value: NewTreatment }) {
  const answer = value.answer === null ? null : value.answer ? "Yes" : "No";
  const reason = answer ? value.text.replace(/^\W*(yes|no)\b\s*[:.,;-]?\s*/i, "") : value.text;
  return (
    <p className="text-sm break-words whitespace-pre-wrap">
      {answer ? <span className="font-medium">{answer}</span> : null}
      {value.as_of ? <span className="text-gray-600"> as of {value.as_of}</span> : null}
      {answer || value.as_of ? ": " : null}
      {reason}
    </p>
  );
}
