import { mkdtemp, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { fileURLToPath } from "node:url";
import {
  contentText,
  createAssistantMessageEventStream,
  getCurrentSystemPrompt,
  getCurrentTools,
  type AssistantMessage,
  type ToolCall,
  type TranscriptContext,
} from "@earendil-works/pi-ai";
import {
  createAgentSession,
  DefaultResourceLoader,
  ModelRuntime,
  SessionManager,
  SettingsManager,
  type AgentSession,
  type ExtensionError,
  type ExtensionFactory,
} from "@earendil-works/pi-coding-agent";
import { Type } from "typebox";
import { afterEach, describe, expect, it, vi } from "vitest";

const HANDOFF =
  "## Current objective\nFinish the authorized implementation.\n\n" +
  "## Current state\nKeep src/important.ts and the exact value alpha-42.\n\n" +
  "## Next action\nRun the focused tests.";

type Response = (
  | { text: string; stopReason?: "aborted" }
  | { decision: "continue" | "stop" }
  | { tool: string; arguments: ToolCall["arguments"] }
) & { inputTokens?: number };

const sessions: AgentSession[] = [];
const directories: string[] = [];

afterEach(async () => {
  for (const session of sessions.splice(0)) {
    await session.abort();
    session.dispose();
  }
  for (const directory of directories.splice(0)) {
    await rm(directory, { recursive: true, force: true });
  }
  vi.unstubAllEnvs();
});

// Only the model stream is simulated. Pi owns persistence, context projection,
// tool execution, native summarization, compaction and continuation scheduling.
async function createRuntime(
  responses: Response[],
  additionalExtensions: ExtensionFactory[] = [],
  nativeAutoCompaction = false,
) {
  const directory = await mkdtemp(join(tmpdir(), "pi-supercompact-test-"));
  directories.push(directory);
  vi.stubEnv("PI_CODING_AGENT_DIR", directory);

  const requests: TranscriptContext[] = [];
  const errors: ExtensionError[] = [];
  const modelRuntime = await ModelRuntime.create({
    authPath: join(directory, "auth.json"),
    modelsPath: null,
    refreshOnCreate: false,
  });
  const agentRequests: TranscriptContext[] = [];
  const compactionRequests: TranscriptContext[] = [];
  modelRuntime.registerProvider("supercompact-test", {
    api: "supercompact-test-api",
    apiKey: "local-test-key",
    baseUrl: "https://invalid.example",
    models: [
      {
        id: "deterministic",
        name: "Deterministic local test",
        reasoning: false,
        input: ["text"],
        cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 },
        contextWindow: 200000,
        maxTokens: 8192,
      },
    ],
    streamSimple(model, context) {
      requests.push(structuredClone(context));
      const summarizing = getCurrentSystemPrompt(context.messages).startsWith(
        "You are a context summarization assistant.",
      );
      (summarizing ? compactionRequests : agentRequests).push(
        structuredClone(context),
      );
      const response: Response | undefined = summarizing
        ? { text: "Native compaction summary." }
        : responses[agentRequests.length - 1];
      if (!response) {
        throw new Error(`Unexpected model request ${requests.length}`);
      }
      const stream = createAssistantMessageEventStream();
      queueMicrotask(() => {
        const message: AssistantMessage = {
          role: "assistant",
          api: model.api,
          provider: model.provider,
          model: model.id,
          content: [],
          stopReason: "pending",
          timestamp: Date.now(),
          usage: {
            input: response.inputTokens ?? 100,
            output: 20,
            cacheRead: 0,
            cacheWrite: 0,
            totalTokens: (response.inputTokens ?? 100) + 20,
            cost: {
              input: 0,
              output: 0,
              cacheRead: 0,
              cacheWrite: 0,
              total: 0,
            },
          },
        };
        stream.push({ type: "start", partial: message });
        if ("decision" in response || "tool" in response) {
          const toolCall: ToolCall = {
            type: "toolCall",
            id: `call-${agentRequests.length}`,
            name:
              "decision" in response
                ? "record_supercompact_decision"
                : response.tool,
            arguments:
              "decision" in response
                ? { continuation: response.decision }
                : response.arguments,
          };
          message.content.push(toolCall);
          stream.push({
            type: "toolcall_start",
            contentIndex: 0,
            partial: message,
          });
          stream.push({
            type: "toolcall_end",
            contentIndex: 0,
            toolCall,
            partial: message,
          });
          message.stopReason = "toolUse";
          stream.push({ type: "done", reason: "toolUse", message });
        } else {
          message.content.push({ type: "text", text: response.text });
          stream.push({
            type: "text_start",
            contentIndex: 0,
            partial: message,
          });
          stream.push({
            type: "text_delta",
            contentIndex: 0,
            delta: response.text,
            partial: message,
          });
          stream.push({
            type: "text_end",
            contentIndex: 0,
            content: response.text,
            partial: message,
          });
          message.stopReason = response.stopReason ?? "stop";
          if (message.stopReason === "aborted") {
            message.errorMessage = "Test request cancelled.";
            stream.push({ type: "error", reason: "aborted", error: message });
          } else {
            stream.push({ type: "done", reason: "stop", message });
          }
        }
        stream.end();
      });
      return stream;
    },
  });

  const settingsManager = SettingsManager.inMemory({
    compaction: {
      enabled: nativeAutoCompaction,
      reserveTokens: 8192,
      keepRecentTokens: 1,
    },
    retry: { enabled: false },
  });
  const resourceLoader = new DefaultResourceLoader({
    cwd: directory,
    agentDir: directory,
    settingsManager,
    noExtensions: true,
    noSkills: true,
    noPromptTemplates: true,
    noThemes: true,
    noContextFiles: true,
    additionalExtensionPaths: [
      fileURLToPath(new URL("../src/index.ts", import.meta.url)),
    ],
    extensionFactories: additionalExtensions,
  });
  await resourceLoader.reload();
  expect(resourceLoader.getExtensions().errors).toEqual([]);

  const model = modelRuntime.getModel("supercompact-test", "deterministic");
  if (!model) throw new Error("Test model not registered");
  const { session } = await createAgentSession({
    cwd: directory,
    agentDir: directory,
    modelRuntime,
    model,
    thinkingLevel: "off",
    settingsManager,
    sessionManager: SessionManager.inMemory(directory),
    resourceLoader,
    noTools: "builtin",
  });
  sessions.push(session);
  await session.bindExtensions({
    mode: "print",
    onError: (error) => errors.push(error),
  });

  const restored = () =>
    session.sessionManager
      .getBranch()
      .filter(
        (entry) =>
          entry.type === "custom_message" &&
          entry.customType === "pi-supercompact:context",
      );
  return {
    session,
    requests,
    agentRequests,
    compactionRequests,
    errors,
    restored,
  };
}

describe("Pi stable runtime", () => {
  it("force-compacts once and restores the exact handoff without continuing a stop workflow", async () => {
    const runtime = await createRuntime([
      { text: "Initial task state." },
      { decision: "stop" },
      { text: HANDOFF },
      { text: "Saved handoff inspected." },
    ]);
    await runtime.session.prompt("Work on the authorized task.");
    await runtime.session.prompt("/supercompact force --stop");

    await expect
      .poll(() => runtime.restored().length, { timeout: 5000 })
      .toBe(1);
    await runtime.session.waitForIdle();

    expect(runtime.errors).toEqual([]);
    expect(runtime.agentRequests).toHaveLength(3);
    expect(runtime.compactionRequests.length).toBeGreaterThan(0);
    expect(
      runtime.session.sessionManager
        .getBranch()
        .filter((entry) => entry.type === "compaction"),
    ).toHaveLength(1);
    expect(runtime.restored()[0]).toMatchObject({
      display: false,
      details: { summary: HANDOFF, continuation: "stop" },
    });
    await runtime.session.prompt("Inspect the saved handoff.");
    const context = runtime.agentRequests.at(-1)!;
    expect(getCurrentSystemPrompt(context.messages)).not.toBe("");
    expect(getCurrentTools(context.messages).map((tool) => tool.name)).toEqual([
      "record_supercompact_decision",
      "supercompact",
    ]);
    expect(
      context.messages.filter(
        (message) =>
          message.role === "user" &&
          contentText(message.content).includes(HANDOFF),
      ),
    ).toHaveLength(1);
    expect(runtime.errors).toEqual([]);
  }, 15000);

  it("prepares, compacts and continues once in the same session without a redundant decision turn", async () => {
    const runtime = await createRuntime([
      { text: "Initial task state." },
      {
        tool: "supercompact",
        arguments: {
          continuation: "continue",
          nextAction: "Run the focused tests.",
        },
      },
      { text: HANDOFF },
      { text: "Focused tests completed." },
    ]);
    await runtime.session.prompt("Work on the authorized task.");
    const sessionId = runtime.session.sessionManager.getSessionId();
    await runtime.session.prompt("/supercompact run --continue");

    await expect.poll(() => runtime.agentRequests.length).toBe(4);
    await runtime.session.waitForIdle();

    expect(runtime.errors).toEqual([]);
    expect(runtime.session.sessionManager.getSessionId()).toBe(sessionId);
    expect(runtime.restored()).toHaveLength(1);
    expect(runtime.restored()[0]).toMatchObject({
      details: { summary: HANDOFF, continuation: "continue" },
    });
    expect(runtime.session.getLastAssistantText()).toBe(
      "Focused tests completed.",
    );
    const resumed = runtime.agentRequests[3];
    expect(
      resumed.messages.some(
        (message) =>
          message.role === "user" &&
          contentText(message.content).includes(HANDOFF) &&
          contentText(message.content).includes(
            "Continue the previously authorized incomplete work now.",
          ),
      ),
    ).toBe(true);
    expect(
      resumed.messages.flatMap((message) =>
        message.role === "assistant"
          ? message.content.filter(
              (part) =>
                part.type === "toolCall" &&
                part.name === "record_supercompact_decision",
            )
          : [],
      ),
    ).toEqual([]);
  });

  it("cancels an aborted decision turn without compaction or an automatic correction", async () => {
    const runtime = await createRuntime([
      { text: "Initial task state." },
      { text: "", stopReason: "aborted" },
      { text: "Normal work resumed." },
    ]);
    await runtime.session.prompt("Work on the authorized task.");
    await runtime.session.prompt("/supercompact force");
    await expect.poll(() => runtime.agentRequests.length).toBe(2);
    await runtime.session.waitForIdle();

    expect(runtime.compactionRequests).toEqual([]);
    expect(runtime.restored()).toEqual([]);
    await runtime.session.prompt("Resume ordinary work.");
    expect(runtime.session.getLastAssistantText()).toBe("Normal work resumed.");
    expect(runtime.errors).toEqual([]);
    expect(runtime.agentRequests).toHaveLength(3);
  });

  it("rejects nested calls to both workflow tools through Pi's real tool-execution boundary", async () => {
    const nestedErrors: string[] = [];
    const callableTools: string[] = [];
    const runtime = await createRuntime(
      [
        { tool: "nested_probe", arguments: {} },
        { text: "Nested execution checked." },
      ],
      [
        (pi) => {
          pi.registerTool({
            name: "nested_probe",
            label: "Nested probe",
            description: "Probe nested workflow control.",
            parameters: Type.Object({}),
            async execute(_id, _params, _signal, _update, ctx) {
              callableTools.push(...ctx.tools.map((tool) => tool.name));
              for (const name of [
                "supercompact",
                "record_supercompact_decision",
              ]) {
                const outcome = await ctx.executeTool(name, {});
                expect(outcome.isError).toBe(true);
                nestedErrors.push(contentText(outcome.result.content));
              }
              return {
                content: [{ type: "text", text: "Checked." }],
                details: {},
              };
            },
          });
        },
      ],
    );
    await runtime.session.prompt("Check nested workflow tool access.");

    expect(callableTools).not.toContain("supercompact");
    expect(callableTools).not.toContain("record_supercompact_decision");
    expect(nestedErrors).toHaveLength(2);
    expect(nestedErrors[0]).toContain("supercompact");
    expect(nestedErrors[1]).toContain("record_supercompact_decision");
    expect(runtime.restored()).toEqual([]);
    expect(runtime.compactionRequests).toEqual([]);
    expect(runtime.errors).toEqual([]);
  });

  it("automatically prepares at the percentage boundary and resumes authorized work once", async () => {
    const runtime = await createRuntime([
      { text: "Task in progress.", inputTokens: 165000 },
      {
        tool: "supercompact",
        arguments: {
          continuation: "continue",
          nextAction: "Run the focused tests.",
        },
      },
      { text: HANDOFF },
      { text: "Authorized next action completed." },
    ]);
    await runtime.session.prompt("/supercompact auto-enable");
    await runtime.session.prompt("Work on the authorized task.");
    await expect.poll(() => runtime.agentRequests.length).toBe(4);
    await runtime.session.waitForIdle();

    expect(runtime.errors).toEqual([]);
    expect(runtime.restored()).toHaveLength(1);
    expect(runtime.restored()[0]).toMatchObject({
      details: {
        continuation: "continue",
        preparation: { authorization: "automatic-no-confirm" },
      },
    });
    expect(
      runtime.agentRequests[1].messages.some(
        (message) =>
          message.role === "user" &&
          contentText(message.content).includes(
            "Automatic supercompact was triggered",
          ),
      ),
    ).toBe(true);
    expect(runtime.session.getLastAssistantText()).toBe(
      "Authorized next action completed.",
    );
  });

  it("takes the automatic force path when context first reaches the hard boundary", async () => {
    const runtime = await createRuntime([
      { text: "Task awaiting user input.", inputTokens: 185000 },
      { decision: "stop" },
      { text: HANDOFF },
    ]);
    await runtime.session.prompt("/supercompact auto-enable");
    await runtime.session.prompt("Work on the authorized task.");
    await expect.poll(() => runtime.restored().length).toBe(1);
    await runtime.session.waitForIdle();

    expect(runtime.errors).toEqual([]);
    expect(runtime.agentRequests).toHaveLength(3);
    expect(
      runtime.agentRequests[1].messages.some(
        (message) =>
          message.role === "user" &&
          contentText(message.content).includes(
            "Automatic supercompact is recording its continuation decision",
          ),
      ),
    ).toBe(true);
    expect(runtime.restored()[0]).toMatchObject({
      details: { continuation: "stop", summary: HANDOFF },
    });
  });

  it("keeps only the latest exact handoff in provider context across repeated compactions", async () => {
    const secondHandoff =
      "## Current state\nThe focused tests passed.\n\n" +
      "## Next action\nWait for approval before publishing.";
    const runtime = await createRuntime([
      { text: "Initial task state." },
      { decision: "stop" },
      { text: HANDOFF },
      { text: "Focused tests passed." },
      { decision: "stop" },
      { text: secondHandoff },
      { text: "Latest handoff inspected." },
    ]);
    await runtime.session.prompt("Work on the authorized task.");
    await runtime.session.prompt("/supercompact force --stop");
    await expect.poll(() => runtime.restored().length).toBe(1);
    await runtime.session.waitForIdle();

    await runtime.session.prompt("Run the focused tests.");
    await runtime.session.prompt("/supercompact force --stop");
    await expect.poll(() => runtime.restored().length).toBe(2);
    await runtime.session.waitForIdle();

    await runtime.session.prompt("Inspect the latest handoff.");
    const context = runtime.agentRequests.at(-1)!;
    const handoffs = context.messages.filter(
      (message) =>
        message.role === "user" &&
        contentText(message.content).includes("# Supercompaction context"),
    );
    expect(handoffs).toHaveLength(1);
    expect(contentText(handoffs[0].content)).toContain(secondHandoff);
    expect(contentText(handoffs[0].content)).not.toContain(HANDOFF);
    expect(getCurrentSystemPrompt(context.messages)).not.toBe("");
    expect(getCurrentTools(context.messages)).toHaveLength(2);
    expect(
      runtime.session.sessionManager
        .getBranch()
        .filter((entry) => entry.type === "compaction"),
    ).toHaveLength(2);
    expect(runtime.errors).toEqual([]);
    expect(runtime.agentRequests).toHaveLength(7);
  });

  it("reuses native threshold compaction after the handoff instead of compacting twice", async () => {
    const runtime = await createRuntime(
      [
        { text: "Initial task state." },
        { decision: "continue" },
        { text: HANDOFF, inputTokens: 195000 },
        { text: "Authorized next action completed." },
      ],
      [],
      true,
    );
    const reasons: string[] = [];
    runtime.session.subscribe((event) => {
      if (event.type === "compaction_start") reasons.push(event.reason);
    });
    await runtime.session.prompt("Work on the authorized task.");
    await runtime.session.prompt("/supercompact force --continue");
    await expect.poll(() => runtime.agentRequests.length).toBe(4);
    await runtime.session.waitForIdle();

    expect(reasons).toEqual(["threshold"]);
    expect(runtime.restored()).toHaveLength(1);
    expect(
      runtime.session.sessionManager
        .getBranch()
        .filter((entry) => entry.type === "compaction"),
    ).toHaveLength(1);
    expect(runtime.errors).toEqual([]);
    expect(runtime.session.getLastAssistantText()).toBe(
      "Authorized next action completed.",
    );
  });
});
