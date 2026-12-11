/**
 * SeaMem DSH plugin: pre-step recall, injected as a DSH plugin message.
 *
 * Capture stays on the SeaMem DSH watcher; this plugin adds the in-process
 * recall timing that a filesystem watcher cannot provide. Every failure is
 * fail-open: a missing command, timeout or malformed output leaves the
 * model's step unchanged.
 */
import { execFile } from "node:child_process";
import { appendFileSync } from "node:fs";
import { promisify } from "node:util";
import { createUserMessage } from "@deepseek-ai/dsh-llm";

export const name = "seamem-dsh-memory";
export const inject = [];

const exec = promisify(execFile);
const DEFAULT_TIMEOUT_MS = 2000;
const DEFAULT_MAX_CHARS = 6000;
const DEFAULT_MIN_CHARS = 6;

function trace(message) {
  const path = process.env.SEAMEM_DSH_LOG;
  if (!path) return;
  try {
    appendFileSync(path, `${new Date().toISOString()} ${message}\n`);
  } catch {
    /* diagnostics must never break a step */
  }
}

function textOf(message) {
  const content = message?.content;
  if (typeof content === "string") return content;
  if (!Array.isArray(content)) return "";
  return content
    .filter(part => part?.type === "text" && typeof part.text === "string")
    .map(part => part.text)
    .join("\n");
}

/** Only real user input counts; plugin/tool/context blocks must not query. */
function userPrompt(messages) {
  return (messages || [])
    .filter(message => message?.role === "user" && message?.source?.kind !== "tool")
    .filter(message => {
      const kind = message?.source?.kind;
      return !(typeof kind === "string" && (kind === "plugin" || kind.startsWith("plugin:")));
    })
    .map(textOf)
    .filter(Boolean)
    .join("\n\n")
    .trim()
    .slice(-4000);
}

function resolveConfig(input = {}) {
  return {
    command: typeof input.command === "string" ? input.command : "",
    project: typeof input.project === "string" && input.project
      ? input.project
      : (process.env.SEAMEM_PROJECT || process.cwd()),
    timeoutMs: Number.isFinite(input.timeoutMs) ? input.timeoutMs : DEFAULT_TIMEOUT_MS,
    maxChars: Number.isFinite(input.maxChars) ? input.maxChars : DEFAULT_MAX_CHARS,
    minChars: Number.isFinite(input.minChars) ? input.minChars : DEFAULT_MIN_CHARS,
  };
}

async function recall(config, prompt) {
  if (!config.command || !prompt || prompt.startsWith("/") || prompt.length < config.minChars) {
    return "";
  }
  const { stdout } = await exec(
    config.command,
    ["recall", "--project", config.project, "--query", prompt],
    {
      timeout: config.timeoutMs,
      maxBuffer: 1 << 20,
      env: { ...process.env, SEAMEM_PROJECT: config.project, SEAMEM_HARNESS: "dsh" },
    },
  );
  const text = String(stdout || "").trim();
  if (!text || text.startsWith("(no evidence")) return "";
  return text.slice(0, config.maxChars);
}

export function apply(ctx, input = {}) {
  const config = resolveConfig(input);
  trace(`apply command=${config.command ? "set" : "missing"} project=${config.project}`);
  if (!config.command) {
    ctx.logger?.warn?.("[seamem:dsh] no command configured; pre-step recall is off");
    return;
  }
  ctx.on("agent/pre-step", async ({ signal }, next) => {
    const decision = await next();
    if (decision.kind !== "enter" || signal?.aborted) return decision;
    const prompt = userPrompt(decision.messages);
    if (!prompt) return decision;
    try {
      const text = await recall(config, prompt);
      trace(`pre-step prompt=${prompt.length} recall=${text.length}`);
      if (!text || signal?.aborted) return decision;
      const message = createUserMessage({
        content: [{ type: "text", text }],
        source: {
          kind: name,
          form: "recall",
          sections: [{ name, text }],
        },
      });
      return { ...decision, messages: [...decision.messages, message] };
    } catch (error) {
      ctx.logger?.debug?.(`[seamem:dsh] recall skipped: ${error?.message || String(error)}`);
      return decision;
    }
  }, { prepend: true });
}
