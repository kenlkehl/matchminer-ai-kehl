import { useMutation } from "@tanstack/react-query";
import { cn } from "cn";
import { DownloadIcon } from "lucide-react";

import { Button } from "@/components/ui/button";
import { Spinner } from "@/components/ui/spinner";
import { downloadPost } from "@/lib/api";
import type { Scorer } from "@/lib/llm-decisions";

import type { Requirements } from "./match-requirements";

type Format = "pdf" | "csv";

/**
 * What a download's body holds (the server's routes/patients.py ExportBody): the results shown, in the page's
 * order, and what only the page knows. The server fills in every text (summaries, criteria, scores) from its own
 * state, from these IDs.
 */
export interface ExportBody {
  rows: { id: string; cosine: number }[];
  scorer: "model" | "llm";
  requirements: Requirements;
  /** The filters in use, as labels ("Phase: II"). */
  filters: string[];
  counts: {
    /** Results the search returned. */
    retrieved: number;
    /** Patients or cohorts it searched. */
    searched: number;
    /** Hidden for not meeting the match requirements. */
    hidden: number;
    /** Not scored yet. */
    unscored: number;
  };
}

export const exportScorer = (scorer: Scorer): ExportBody["scorer"] =>
  scorer === "llm" ? "llm" : "model";

/** Filter labels within the server's limits (50 labels of 200 characters). */
export const filterLabels = (labels: string[]) => labels.slice(0, 50).map((l) => l.slice(0, 200));

/**
 * "PDF" and "CSV" downloads of the results a page shows (Find patients, Patient-centric Trials). The server builds
 * the file from the body `buildBody` returns when a button is clicked; in real mode its name begins with "phi-".
 */
export function ExportButtons<T extends ExportBody>({
  path,
  fallbackName,
  buildBody,
  disabled,
  className,
}: {
  path: string;
  /** The file's name (without extension) if the server gives none. */
  fallbackName: string;
  buildBody: () => T;
  disabled?: boolean;
  className?: string;
}) {
  const save = useMutation({
    mutationFn: (format: Format) =>
      downloadPost(path, { ...buildBody(), format }, `${fallbackName}.${format}`),
  });
  return (
    <span className={cn("flex flex-wrap items-center gap-2 print:hidden", className)}>
      {(["pdf", "csv"] as const).map((format) => (
        <Button
          key={format}
          size="sm"
          variant="outline"
          disabled={disabled || save.isPending}
          title={
            format === "pdf"
              ? "Download the results shown as a PDF: the search, a table and a section per result"
              : "Download the results shown as a CSV, one row per result"
          }
          onClick={() => {
            save.mutate(format);
          }}
        >
          {save.isPending && save.variables === format ? <Spinner /> : <DownloadIcon />}
          {format.toUpperCase()}
        </Button>
      ))}
      {save.isError ? <span className="text-sm text-red-700">{save.error.message}</span> : null}
    </span>
  );
}
