import { createFileRoute } from "@tanstack/react-router";

import { ConcordanceRunPage } from "@/features/benchmarking/concordance-run-page";

export const Route = createFileRoute("/_app/benchmarking/concordance/$runId")({
  component: ConcordanceRunPage,
});
