import { useQuery } from "@tanstack/react-query";
import { useState } from "react";

import { Button } from "@/components/ui/button";
import { Spinner } from "@/components/ui/spinner";
import { api } from "@/lib/api";

/** GET /api/mcp (matchminer_ai/apps/dashboard/mcp_server). */
interface McpInfo {
  enabled: boolean;
  path: string;
  mode: "real" | "synthetic";
  token_required: boolean;
  off_reason: string | null;
  tools: string[];
  phi: boolean;
}

/** A command or URL with a Copy button. */
function CopyBlock({ text }: { text: string }) {
  const [copied, setCopied] = useState(false);
  return (
    <div className="flex items-start gap-2">
      <pre className="min-w-0 flex-1 overflow-x-auto rounded-md border border-gray-200 bg-gray-50 px-3 py-2 font-mono text-xs whitespace-pre-wrap break-all text-gray-800">
        {text}
      </pre>
      <Button
        size="xs"
        variant="outline"
        onClick={() => {
          void navigator.clipboard.writeText(text).then(() => {
            setCopied(true);
          });
        }}
      >
        {copied ? "Copied" : "Copy"}
      </Button>
    </div>
  );
}

/**
 * Connect your own LLM: the dashboard's MCP endpoint (/mcp), whether it is on, and setup for Claude
 * Code and ChatGPT. Their own model does the LLM work; this app runs retrieval, the decision model
 * and structured-record screening, and returns prompts for the rest.
 */
export function McpPanel() {
  const info = useQuery({ queryKey: ["mcp"], queryFn: () => api.get<McpInfo>("/api/mcp") });
  if (info.isError) return <p className="text-red-700">{info.error.message}</p>;
  const d = info.data;
  if (!d) return <Spinner />;
  const url = `${window.location.origin}${d.path}`;
  if (!d.enabled)
    return (
      <p className="rounded-md bg-sky-50 px-3 py-2 text-sm text-sky-900">
        This dashboard does not serve MCP: {d.off_reason ?? "turned off"}.
        {d.mode === "real"
          ? " In real mode it is served only when the dashboard is started with --mcp, and its tool results then carry patient data (PHI) to the client's model."
          : " Synthetic mode serves it unless started with --no-mcp (or MMAI_DASH_MCP=false)."}
      </p>
    );
  const tokenFile = "~/.config/mmai-dashboard/access_token";
  const claude = d.token_required
    ? `claude mcp add --transport http matchminer-ai ${url} --header "Authorization: Bearer $(cat ${tokenFile})"`
    : `claude mcp add --transport http matchminer-ai ${url}`;
  const https = window.location.protocol === "https:";
  return (
    <div className="flex flex-col gap-3 text-sm">
      <p className="text-gray-700">
        Use MatchMiner-AI from your own LLM harness, such as Claude Code or ChatGPT, over MCP. The
        dashboard runs TrialSpace retrieval, the decision model, structured-record screening and
        trial management; for the LLM steps (LLM decision checks, per-criterion checks, structured
        extraction, criteria labels) its tools return the app&apos;s own prompts for your model to
        answer. It never calls an LLM for you. Results are research screening signals for review, not
        eligibility determinations.
      </p>
      {d.phi ? (
        <p className="rounded-md border border-red-200 bg-red-50 px-3 py-2 text-red-900">
          Real data: tool results carry patient data (PHI) to whatever model your harness uses.
          Connect only a model and harness approved for PHI. The endpoint is on this machine only
          (forward the port with ssh -L) and needs the access token.
        </p>
      ) : null}
      <div>
        <p className="mb-1 font-medium text-gray-800">MCP server URL</p>
        <CopyBlock text={url} />
      </div>
      <div>
        <p className="mb-1 font-medium text-gray-800">Claude Code</p>
        <CopyBlock text={claude} />
        <p className="mt-1 text-xs text-gray-500">
          {d.token_required
            ? `The shell reads the access token (from ${tokenFile}, or use the value of MMAI_DASH_ACCESS_TOKEN if the dashboard was given one) and Claude Code keeps it in its own configuration: keep that private. `
            : ""}
          Then ask Claude about this dashboard&apos;s trials and patients; it starts with the overview
          tool.
        </p>
      </div>
      <div>
        <p className="mb-1 font-medium text-gray-800">ChatGPT</p>
        {d.mode === "real" ? (
          <p className="text-gray-600">
            Not for real mode: ChatGPT reaches a connector over the internet, and this endpoint serves
            patient data on this machine only.
          </p>
        ) : (
          <p className="text-gray-600">
            In ChatGPT&apos;s settings, add a custom connector (developer mode) with the MCP server URL
            above and no authentication.
            {https
              ? ""
              : " ChatGPT needs a public https URL, such as the Hugging Face Space's; this address is not one."}
          </p>
        )}
      </div>
      <p className="text-xs text-gray-500">
        {d.tools.length} tools: {d.tools.join(", ")}. See How this works or the dashboard
        documentation&apos;s MCP section.
      </p>
    </div>
  );
}
