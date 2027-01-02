#!/usr/bin/env node
import { spawn } from 'node:child_process';
import { randomBytes } from 'node:crypto';
import { once } from 'node:events';
import { readFileSync, symlinkSync, writeFileSync } from 'node:fs';
import { mkdtemp, rm } from 'node:fs/promises';
import { createServer, request as httpRequest } from 'node:http';
import { request as httpsRequest } from 'node:https';
import { homedir, tmpdir } from 'node:os';
import { join, resolve } from 'node:path';
import { createInterface } from 'node:readline';
import { Transform } from 'node:stream';
import { json } from 'node:stream/consumers';
import { pipeline } from 'node:stream/promises';
import { setTimeout as delay } from 'node:timers/promises';
import { fileURLToPath } from 'node:url';

const asking = process.argv[2] === 'ask';
const model = process.argv[asking ? 3 : 2];
let reportedModel = asking ? undefined : model; // Only log a caller's choice once the router lists it.
const key = process.env.KREPIS_ROUTER_KEY;
const signIn = process.env.CLAUDE_CODE_OAUTH_TOKEN;
// Which part of the product asks and for which task, such as "reviewer example#12", for the router's record of calls.
// The router keeps the value only if it holds nothing else, and a header can't hold every character.
const callSite = (process.env.KREPIS_CALL_SITE || 'unknown').replace(/[^\x20-\x7e]/g, '?');
// The caller's trace, in the variable and the form of W3C Trace Context, so that the router's record can be joined to it.
const trace = /^00-(?!0{32})[0-9a-f]{32}-(?!0{16})[0-9a-f]{16}-[0-9a-f]{2}$/.test(process.env.TRACEPARENT ?? '') && { traceparent: process.env.TRACEPARENT };
const origin = { 'krepis-call-site': callSite, ...trace };
// The program's tools can read its variables, so it gets this in place of the router's key. Only the relay takes it.
const pass = randomBytes(24).toString('hex');
const INSTRUCTIONS = 'Before you start, read the instructions of the project in CLAUDE.md or AGENTS.md, if there are any.';
const messages = {
  [-32000]: 'Model sign-in or setup failed',
  [-32003]: 'Model limit reached',
  [-32004]: 'Model is out of credit',
  [-32005]: 'Model is unavailable',
  [-32602]: 'Invalid request',
};
const codes = { 400: -32602, 401: -32000, 402: -32004, 403: -32000, 429: -32003 };

/**
 * A plan pays only for its maker's own program, so each plan has one: the row's `mode` in the router's list names it here.
 *
 * - `path`: what the program may ask the router for, and `work`: what of that is work, whose refusal ends the prompt.
 * - `modes`: the adapter's name for each of ours. Neither limits the program by itself: that is the product's sandbox.
 *   The sandbox also keeps the sign-in from the tools: what a tool can read, the model and the client can see.
 * - `steers`: variables of the product that would steer this program, beside those that no program gets.
 * - `allows`: whether a request for work names a model that it may.
 * - `errors`: the code for an error that the program did not get over. The rest are the sign-in or the setup.
 */
const plans = {
  'claude-plan': {
    family: 'claude',
    adapter: '@agentclientprotocol/claude-agent-acp',
    version: /^anthropic\/claude-plan\/(claude-[\w.-]+)$/,
    path: /^\/anthropic\/v1\/(?:messages(?:\/count_tokens)?|models)(?:\?|$)/,
    work: /^\/anthropic\/v1\/messages(?:\?|$)/,
    // In its plan mode Claude would write a plan and wait for a yes. By default it asks for each command and each change.
    modes: { write: 'auto', review: 'default' },
    signedIn: () => Boolean(signIn),
    // A request without tools is a helper of Claude Code's own: its auto mode has another Claude model judge each command.
    allows: (asked, version) => !asked.tools?.length || asked.model === version,
    errors(data) {
      return {
        rate_limit: -32003, billing_error: -32004, overloaded: -32005, server_error: -32005, transport_lost: -32005,
        invalid_request: -32602,
      }[data?.errorKind];
    },
    environment({ home, address, version }) {
      return {
        CLAUDE_CONFIG_DIR: home, CLAUDE_CODE_TMPDIR: tmpdir(),
        CLAUDE_CODE_OAUTH_TOKEN: signIn,
        ANTHROPIC_BASE_URL: address + '/anthropic',
        ANTHROPIC_CUSTOM_HEADERS: 'x-litellm-api-key: ' + pass,
        ANTHROPIC_MODEL: version, CLAUDE_CODE_SUBAGENT_MODEL: version,
        CLAUDE_AGENT_ACP_PROTOCOL: 'v1',
        CLAUDE_CODE_MAX_RETRIES: '2', // For an answer that stops halfway. The relay tries again for the rest.
        // Not DISABLE_TELEMETRY or CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC: with either, auto mode has no judge and
        // asks for each command.
        DISABLE_ERROR_REPORTING: '1', DISABLE_AUTOUPDATER: '1',
        // Each request says what it is for, so that the router's limit stops new work and lets a running task finish.
        CLAUDE_CODE_GATEWAY_HINT_HEADERS: '1',
      };
    },
    session(params, { version, tools, mode, given, systemPrompt, maxTurns }) {
      const append = joined(given, tools ? '' : INSTRUCTIONS);
      params._meta = {
        claudeCode: {
          options: {
            // None of the project's settings: they can send the sign-in elsewhere, run commands and allow tools.
            // They would bring the project's instructions too, so Claude is told to read those.
            model: version, settingSources: [], persistSession: false,
            ...(systemPrompt ? { systemPrompt: joined(given, systemPrompt, tools ? '' : INSTRUCTIONS) }
              : append ? { systemPrompt: { type: 'preset', preset: 'claude_code', append } } : {}),
            ...(Number.isInteger(maxTurns) ? { maxTurns } : {}),
            ...(tools ? { tools: [] } : {}),
            // A helper agent has a system text of its own, without the operator's instructions. So the work has none.
            ...(given && !tools ? { disallowedTools: ['Agent', 'Workflow'] } : {}),
            // Allowed for as long as the session lasts, so a review asks for these too, and can't follow in this session.
            ...(tools && mode === 'write' ? { allowedTools: (params.mcpServers ?? []).map(({ name }) => 'mcp__' + name + '__*') } : {}),
          },
        },
      };
    },
  },
  'chatgpt-plan': {
    family: 'openai',
    adapter: '@agentclientprotocol/codex-acp',
    version: /^openai\/chatgpt-plan\/([\w.-]+)$/,
    path: /^\/backend-api\/codex\/(?:responses|models)(?:\?|$)/,
    work: /^\/backend-api\/codex\/responses(?:\?|$)/,
    steers: /^(CODEX_|OPENAI_)/,
    // Codex's own sandbox can't start inside the product's. So for a review the product gives a folder that can't be written.
    modes: { write: 'agent-full-access', review: 'agent-full-access' },
    // The file that `codex login` writes. Codex renews it and must keep the new one, so it stays where it is, and this
    // program never reads out what is in it. The product's sandbox keeps the product's tools from it. Of several Codex
    // that renew it at once one gets the new one, and the others find it in the file.
    // Without the file the router adds the sign-in, and none is on this side.
    signedIn() {
      let auth;
      try {
        auth = JSON.parse(readFileSync(codexSignIn(), 'utf8'));
      } catch (error) {
        if (error.code !== 'ENOENT') throw error;
        plan = { ...plan, routed: true, renews: false };
        return true;
      }
      const { tokens } = auth;
      if (tokens?.refresh_token) return true;
      // The agent slot copies a current ChatGPT sign-in without permission to renew it.
      return tokens?.refresh_token === '' && auth.auth_mode === 'chatgpt' && auth.OPENAI_API_KEY === null
        && typeof auth.last_refresh === 'string' && Number.isFinite(Date.parse(auth.last_refresh))
        && [tokens.access_token, tokens.id_token, tokens.account_id].every((value) => typeof value === 'string' && value.length > 0);
    },
    renews: true, // On a 401 Codex renews its sign-in and asks again.
    allows: (asked, version) => asked.model === version,
    errors(data) {
      const info = data?.codexErrorInfo;
      const status = Object.values(Object(info)).find((value) => value?.httpStatusCode)?.httpStatusCode;
      return {
        usageLimitExceeded: -32003, rateLimitExceeded: -32003, serverOverloaded: -32005, internalServerError: -32005, badRequest: -32602,
        contextWindowExceeded: -32602, cyberPolicy: -32602,
        other: -32005, // One prompt that failed. A sign-in that ended is `unauthorized`.
      }[info] ?? (typeof info === 'object' && info ? codes[status] ?? -32005 : undefined);
    },
    environment({ home, address, version }) {
      if (!plan.routed) symlinkSync(codexSignIn(), join(home, 'auth.json'));
      return {
        CODEX_HOME: home, MODEL_PROVIDER: 'krepis', NO_BROWSER: '1', CODEX_ACP_EXTERNAL_SANDBOX: 'true',
        CODEX_CONFIG: JSON.stringify({
          model: version, model_provider: 'krepis',
          model_providers: {
            krepis: {
              name: 'krepis', base_url: address + '/backend-api/codex', wire_api: 'responses', requires_openai_auth: !plan.routed,
              http_headers: { 'x-litellm-api-key': pass },
              request_max_retries: 0, // The relay tries again.
            },
          },
          features: { apps: false, plugins: false },
          analytics: { enabled: false }, check_for_update_on_startup: false,
        }),
      };
    },
    session(params, { home, tools, mode, given, systemPrompt, maxTurns }) {
      if (opened || (tools && (mode !== 'write' || params._meta.krepis?.externalTools !== true))) throw -32602;
      // A whole session has a shell, and what a shell can read, the model and the client can see.
      if (!tools && !plan.routed) {
        note('sign-in beside a shell', {});
        throw -32000;
      }
      opened = true;
      // With only the product's own tools it answers one prompt. Codex can't be without apply_patch: in this mode it asks for
      // each change, and only the product's tools get a yes.
      if (tools) plan = { ...plan, onePrompt: true, modes: { write: 'external-sandbox' } };
      if (Number.isInteger(maxTurns)) turnsLeft = maxTurns;
      // The adapter trusts a project that no file speaks of, and then its .codex may run commands and allow tools.
      // Off is all that searches the web, makes pictures or starts more agents, and beside the product's tools all that
      // reads or runs: then what stays can only talk, or ask for a yes.
      const beside = tools ? ['shell_tool = false', 'view_image = false'] : [];
      writeFileSync(join(home, 'config.toml'), ['web_search = "disabled"', '[features]', ...beside, 'image_generation = false', 'goals = false', 'sleep_tool = false', '[agents]', 'enabled = false', ...(tools ? ['[skills]', 'include_instructions = false'] : []),
        '[projects.' + JSON.stringify(resolve(params.cwd)) + ']', 'trust_level = "untrusted"', ''].join('\n'));
      params._meta = { codex: { ephemeral: true } };
      const text = joined(given, systemPrompt, tools ? '' : INSTRUCTIONS);
      if (text) params.systemPrompt = { mode: 'append', content: [{ type: 'text', text }] };
    },
  },
};
const joined = (...texts) => texts.filter(Boolean).join('\n\n');

/** What the operator tells every agent that writes. Read for each session, so that a new text needs no restart. */
function operatorInstructions() {
  const file = process.env.KREPIS_INSTRUCTIONS_FILE;
  if (file === undefined) return '';
  let reason = 'empty';
  try {
    const text = readFileSync(file, 'utf8').trim();
    if (text) return text;
  } catch (error) {
    reason = error.code;
  }
  note('instructions', { reason });
  throw -32000;
}

const codexSignIn = () => resolve(process.env.CODEX_HOME || join(homedir(), '.codex'), 'auth.json');
let plan = plans['claude-plan']; // Until the router's list says which.
const pending = new Map();
const wantedModes = new Map();
const productTools = new Set(); // The sessions that have only the product's own tools.
let opened = false;
let prompted = false;
let turnsLeft = Infinity; // Only for Codex, which has no limit of its own: how often it may still ask its model.
const reportedModes = new Map(); // By session: the mode that the adapter named last.
let askedMode; // Ours that the caller asked for last. Codex has one mode for both.

/** One line for each failure. A body never goes in: it can quote the sign-in or the request. */
function note(step, facts) {
  process.stderr.write(JSON.stringify({ program: 'krepis-agent', step, model: reportedModel, ...facts }) + '\n');
}

function redact(value) {
  if (typeof value !== 'string') return value;
  for (const secret of [signIn, key && 'sk-' + key, key, pass]) {
    if (secret) value = value.replaceAll(secret, '[redacted]');
  }
  return value;
}

// readline treats these as line endings, but JSON allows both inside a string.
const escapeSeparators = (text) => text.replaceAll('\u2028', '\\u2028').replaceAll('\u2029', '\\u2029');

function acpLines(stream) {
  const input = stream.setEncoding('utf8').pipe(new Transform({
    decodeStrings: false,
    transform(chunk, encoding, done) {
      done(null, escapeSeparators(chunk));
    },
  }));
  return createInterface({ input, crlfDelay: Infinity });
}

function send(message) {
  // Child diagnostics and upstream error bodies can contain credentials.
  const wire = JSON.stringify(message, (_name, value) => redact(value));
  process.stdout.write(wire + '\n');
}

const workedBy = () => ({ workedBy: [{ model: model ?? '', family: plan.family }] });

function fail(id, code, resetsAt) {
  note('failed', { code, meaning: messages[code] });
  send({
    jsonrpc: '2.0', id,
    error: {
      code, message: messages[code],
      data: { ...(resetsAt ? { resetsAt } : {}), _meta: workedBy() },
    },
  });
}

const isoTime = (time) => (Math.abs(time) <= 8.64e15 ? new Date(time).toISOString() : undefined);

function resetTime(headers) {
  const reset = headers['anthropic-ratelimit-unified-reset'] ?? headers['anthropic-ratelimit-requests-reset'];
  const retry = headers['retry-after'];
  const time = reset
    ? (/^\d+$/.test(reset) ? Number(reset) * 1000 : Date.parse(reset))
    : (/^\d+$/.test(retry) ? Date.now() + Number(retry) * 1000 : Date.parse(retry));
  return isoTime(time);
}

const isDown = (status) => status === 408 || status >= 500;

/** Tries again when the other side can't be reached or is down: it may be restarting, or full for a moment. */
async function patiently(call, signal) {
  for (const wait of [1000, 4000, 0]) {
    try {
      const answer = await call();
      const status = answer.status ?? answer.statusCode;
      if (!isDown(status) || !wait) return answer;
      note('trying again', { status });
      answer.destroy?.();
    } catch (error) {
      if (!wait || signal?.aborted) throw error;
      note('trying again', { reason: error.name });
    }
    await delay(wait, undefined, { signal });
  }
}

async function read(router, path) {
  const headers = { authorization: 'Bearer sk-' + key };
  try {
    const response = await patiently(() => fetch(router + path, {
      headers, redirect: 'error', signal: AbortSignal.timeout(5000),
    }));
    // The table of codes is for a model's answers. A router without this list is a wrong address.
    if (!response.ok) throw codes[response.status] ?? (isDown(response.status) ? -32005 : -32000);
    return { rows: (await response.json()).data, usage: response.headers.get('krepis-plan-usage') };
  } catch (error) {
    throw typeof error === 'number' ? error : error instanceof SyntaxError ? -32000 : -32005;
  }
}

/**
 * Whether a new task may start on a plan, from the router's header. A router without a line for its plans has no header.
 * Any other answer than yes or no counts as a broken setup: the router looks again by itself, but most of its causes last
 * until a person repairs them.
 */
function mayStart(usage, mode) {
  if (usage === null) return;
  let said;
  try {
    said = JSON.parse(usage)?.[mode];
  } catch {
    // No answer, like a plan that it does not name.
  }
  if (said?.open === true) return;
  throw said?.open === false ? { code: -32003, resetsAt: isoTime(Date.parse(said.resets_at)) } : -32000;
}

async function listedModel(router) {
  const { rows: listed, usage } = await read(router, '/v1/models');
  const { mode } = listed?.find((row) => row.id === model) ?? {};
  return { mode, usage };
}

async function discover(router) {
  const { mode, usage } = await listedModel(router);
  if (!Object.hasOwn(plans, mode)) throw -32602;
  plan = plans[mode];
  mayStart(usage, mode);
  const { rows: info } = await read(router, '/v1/model/info');
  const versions = new Set(info?.filter((row) => row.model_name === model)
    .map((row) => row.litellm_params?.model));
  const [entry] = versions;
  const version = plan.version.exec(entry ?? '')?.[1];
  if (versions.size !== 1 || !version) throw -32000;
  return version;
}

/** Has no time limit: a long request can take minutes to its first word. The program has one and then hangs up. */
function forward(target, headers, method, body, signal) {
  return new Promise((resolve, reject) => {
    const request = (target.protocol === 'https:' ? httpsRequest : httpRequest)(
      target, { headers, method, signal }, resolve,
    );
    request.once('error', reject);
    request.end(body);
  });
}

// Observe the router's status before the program can wait or retry on its own.
// Forward the program's original request to the fixed router, including its native sign-in.
function relay(router, version, terminal) {
  return createServer(async (incoming, outgoing) => {
    const path = incoming.url;
    if (incoming.headers['x-litellm-api-key'] !== pass || !plan.path.test(path)) {
      outgoing.writeHead(403).end();
      return;
    }
    const target = new URL(router + path);
    const headers = { ...incoming.headers, host: target.host, 'x-litellm-api-key': 'sk-' + key, ...origin };
    const prompt = [...pending].find(([, method]) => method === 'session/prompt')?.[0];
    const work = incoming.method === 'POST' && plan.work.test(path);
    // The program hangs up when a prompt is cancelled. Then nothing has failed.
    const hungUp = new AbortController();
    outgoing.once('close', () => { if (!outgoing.writableEnded) hungUp.abort(); });
    const { signal } = hungUp;
    try {
      const chunks = [];
      for await (const chunk of incoming) chunks.push(chunk);
      const body = Buffer.concat(chunks);
      if (work) {
        const asked = JSON.parse(body);
        // Work is done by the one model that was asked for.
        if (!plan.allows(asked, version)) {
          note('another model', { asked: asked.model }); // A subagent. Only its own request fails.
          const error = { type: 'invalid_request_error', message: 'Only the model ' + version + ' is served here' };
          outgoing.writeHead(400, { 'content-type': 'application/json' }).end(JSON.stringify({ type: 'error', error }));
          return;
        }
        if (turnsLeft <= 0) {
          terminal(prompt);
          return;
        }
        turnsLeft--;
      }
      const once = () => forward(target, headers, incoming.method, body, signal);
      const answer = await (work ? patiently(once, signal) : once());
      const code = codes[answer.statusCode] ?? (isDown(answer.statusCode) ? -32005 : undefined);
      if (work && code) note('refused', { status: answer.statusCode });
      const renewing = plan.renews && answer.statusCode === 401;
      if (work && code && prompt !== undefined && !renewing) {
        const resetsAt = code === -32003 ? resetTime(answer.headers) : undefined;
        answer.destroy();
        outgoing.writeHead(answer.statusCode).end();
        terminal(prompt, code, resetsAt);
        return;
      }
      if (work && renewing) turnsLeft++; // It asks again with a new sign-in.
      outgoing.writeHead(answer.statusCode, answer.headers);
      answer.once('error', () => { if (!signal.aborted) note('answer lost', {}); }); // The program asks again.
      await pipeline(answer, outgoing);
    } catch {
      // An answer that has begun and stops is the program's to ask for again.
      if (signal.aborted || outgoing.headersSent) return;
      outgoing.destroy();
      if (work && prompt !== undefined) terminal(prompt, -32005);
    }
  });
}

function publicModes(payload) {
  const { modes } = plan;
  const ours = (id) => [askedMode, ...Object.keys(modes)].find((name) => modes[name] === id);
  if (payload.modes) {
    const availableModes = Object.entries(modes)
      .filter(([, id]) => payload.modes.availableModes.some((mode) => mode.id === id))
      .map(([id]) => ({ id, name: id === 'write' ? 'Write' : 'Review' }));
    const currentModeId = ours(payload.modes.currentModeId);
    if (currentModeId) payload.modes = { currentModeId, availableModes };
    else delete payload.modes;
  }
  if (payload.currentModeId) {
    payload.currentModeId = ours(payload.currentModeId);
    if (!payload.currentModeId) return false;
  }
  if (payload.configOptions) {
    // ACP configuration can offer model changes. The CLI argument is the only model selector.
    payload.configOptions = payload.configOptions.filter((option) =>
      !['model', 'mode'].includes(option.id) && !['model', 'mode'].includes(option.category));
  }
  delete payload.models;
  return true;
}

async function connect(router, version) {
  const home = await mkdtemp(join(tmpdir(), 'krepis-agent-'));
  let child;
  let stopping = false;
  let stopped;
  let input;
  function killGroup(signal) {
    if (!child?.pid) return;
    try {
      process.kill(-child.pid, signal);
    } catch (error) {
      if (error.code !== 'ESRCH') throw error;
    }
  }
  // Ends everything with one prompt: with an error, or without a *code* because it had all its turns.
  const terminal = (id, code, reset) => {
    if (stopping || !pending.has(id)) return;
    if (code === undefined) {
      pending.delete(id);
      send({ jsonrpc: '2.0', id, result: { stopReason: 'max_turn_requests', _meta: workedBy() } });
    }
    for (const open of pending.keys()) fail(open, code ?? -32005, reset);
    stop();
  };
  const server = relay(router, version, terminal);
  function stop() {
    if (stopping) return;
    stopping = true;
    server.close();
    server.closeAllConnections();
    child?.stdin.end();
    stopped = (async () => {
      // EOF lets the adapter close and reap its own children before group signals.
      await delay(300);
      killGroup('SIGTERM');
      await delay(300);
      killGroup('SIGKILL');
      await rm(home, { recursive: true, force: true });
      input?.close(); // Ends the loop over it below.
      process.stdin.destroy();
    })();
  }
  try {
    server.listen(0, '127.0.0.1');
    await once(server, 'listening');
    const adapter = fileURLToPath(import.meta.resolve(plan.adapter + '/package.json'));
    const noProxy = [process.env.NO_PROXY || process.env.no_proxy, '127.0.0.1'].filter(Boolean).join(',');
    child = spawn(process.execPath, [join(adapter, '..', 'dist', 'index.js')], {
      detached: true,
      stdio: ['pipe', 'pipe', 'ignore'],
      env: {
        // The product's own variables: its tools need them. None of those that steer the program get through.
        ...Object.fromEntries(Object.entries(process.env).filter(([name]) => !/^(KREPIS_|ANTHROPIC_|CLAUDE|DISABLE_TELEMETRY$)/.test(name) && !plan.steers?.test(name))),
        // A proxy of the product's is not for the way to the relay, which is on this machine.
        NO_PROXY: noProxy, no_proxy: noProxy,
        ...plan.environment({ home, version, address: 'http://127.0.0.1:' + server.address().port }),
      },
    });
    const output = acpLines(child.stdout);
    child.stdin.on('error', () => stop());
    child.on('error', () => stop());
    child.on('exit', () => {
      if (!stopping) {
        for (const id of pending.keys()) fail(id, -32000);
      }
      stop();
    });
    output.on('line', (line) => {
      if (stopping) return;
      let message;
      try {
        message = JSON.parse(line);
      } catch {
        return; // The adapter may write diagnostics during startup.
      }
      if (!message.method) {
        const method = pending.get(message.id);
        if (!pending.delete(message.id)) return;
        if (message.error) {
          const code = message.error.code;
          const reset = Date.parse(message.error.data?.resetsAt);
          fail(message.id, Object.hasOwn(messages, code) ? code : code === -32600 ? -32602
            : plan.errors(message.error.data) ?? -32000,
            isoTime(reset));
          return;
        }
        if (message.result) {
          const { wanted, sessionId, tools } = wantedModes.get(message.id) ?? {};
          wantedModes.delete(message.id);
          if (wanted && (message.result.modes?.currentModeId ?? reportedModes.get(sessionId)) !== wanted) {
            // The adapter goes on in another mode when it can't set this one: one that writes, or one that asks for
            // each command, as with a model that has no auto mode.
            note('mode not set', { wanted });
            fail(message.id, -32000);
            return;
          }
          if (tools) productTools.add(message.result.sessionId);
          if (message.result.modes) reportedModes.set(message.result.sessionId, message.result.modes.currentModeId);
          publicModes(message.result);
          if (method === 'session/prompt') {
            message.result._meta = workedBy();
            if (message.result.usage) delete message.result.usage.cost;
          }
        }
      }
      if (message.method === 'session/request_permission' && plan.onePrompt) {
        // The product's tools need no question. Any other ends the prompt unanswered, so it never runs.
        if (message.params._meta?.is_mcp_tool_approval !== true) {
          note('wanted a tool that is not the product\'s', {});
          terminal([...pending].find(([, method]) => method === 'session/prompt')?.[0], -32005);
          return;
        }
        const { optionId } = message.params.options.find(({ kind }) => kind === 'allow_once');
        child.stdin.write(JSON.stringify({ jsonrpc: '2.0', id: message.id, result: { outcome: { outcome: 'selected', optionId } } }) + '\n');
        return;
      }
      const update = message.method === 'session/update' && message.params?.update;
      if (update) {
        const mode = update.configOptions?.find((option) => option.id === 'mode');
        const reported = mode?.currentValue ?? update.currentModeId;
        if (reported) reportedModes.set(message.params.sessionId, reported);
        if (!publicModes(update)) return;
        delete update.cost;
        if (update.usage) delete update.usage.cost;
      }
      send(message);
    });
    for (const signal of ['SIGINT', 'SIGTERM', 'SIGHUP']) process.once(signal, stop);
    // Not before: a line that comes while nothing reads the lines is lost.
    input = acpLines(process.stdin);
    for await (const line of input) {
      if (stopping) break;
      let message;
      try {
        message = JSON.parse(line);
      } catch {
        fail(null, -32602);
        continue;
      }
      const { id, method } = message;
      if (method === 'session/new') {
        const params = message.params;
        const meta = params?._meta?.krepis;
        if (!params || typeof (meta?.systemPrompt ?? '') !== 'string' || (meta?.mode !== undefined && !Object.hasOwn(plan.modes, meta.mode))) {
          fail(id, -32602);
          continue;
        }
        const tools = meta?.externalTools === true || params._meta?.claudeCode?.options?.tools?.length === 0;
        const mode = meta?.mode ?? 'write';
        try {
          const given = mode === 'write' ? operatorInstructions() : '';
          plan.session(params, { home, version, tools, mode, given, systemPrompt: meta?.systemPrompt, maxTurns: meta?.maxTurns });
        } catch (error) {
          fail(id, typeof error === 'number' ? error : -32000);
          continue;
        }
        wantedModes.set(id, { wanted: !tools || mode === 'review' || plan.onePrompt ? plan.modes[mode] : undefined, tools });
        params.configOptions = [{ configId: 'mode', value: plan.modes[mode] }];
        askedMode = mode;
      } else if (method === 'session/set_mode') {
        if (!Object.hasOwn(plan.modes, message.params?.modeId) || productTools.has(message.params.sessionId)) {
          fail(id, -32602);
          continue;
        }
        const { modeId, sessionId } = message.params;
        message.params.modeId = plan.modes[modeId];
        askedMode = modeId;
        wantedModes.set(id, { wanted: message.params.modeId, sessionId }); // The answer is empty: the adapter names the mode before it.
      } else if (method && !['initialize', 'session/prompt', 'session/cancel'].includes(method)) {
        if (id !== undefined) fail(id, -32602);
        continue;
      }
      if (method === 'session/prompt') {
        if ([...pending.values()].includes(method) || (plan.onePrompt && prompted)) {
          fail(id, -32602);
          continue;
        }
        prompted = true;
      }
      if (method && id !== undefined) pending.set(id, method);
      child.stdin.write(escapeSeparators(JSON.stringify(message)) + '\n');
    }
  } finally {
    stop();
    await stopped;
  }
}

async function askPlan({ system, prompt }) {
  // One question is no agent at work, so it gets no instructions of the operator's.
  const { KREPIS_INSTRUCTIONS_FILE: _, ...env } = process.env;
  const child = spawn(process.execPath, [process.argv[1], model], { env, stdio: ['pipe', 'pipe', 'ignore'] });
  await once(child, 'spawn');
  const closed = once(child, 'close');
  const stop = () => child.kill(); // The connector reaps the whole adapter group.
  for (const signal of ['SIGINT', 'SIGTERM']) process.on(signal, stop);
  child.stdin.once('error', stop);
  const lines = acpLines(child.stdout)[Symbol.asyncIterator]();
  let next = 0;
  let text = '';
  let messageId;
  async function call(method, params) {
    const id = ++next;
    child.stdin.write(JSON.stringify({ jsonrpc: '2.0', id, method, params }) + '\n');
    for (;;) {
      const line = await lines.next();
      if (line.done) throw -32005;
      const message = JSON.parse(line.value);
      if (message.method === 'session/update') {
        const update = message.params.update;
        if (update.sessionUpdate === 'agent_message_chunk' && method === 'session/prompt') {
          if (update.messageId != null && update.messageId !== messageId) {
            messageId = update.messageId;
            text = '';
          }
          if (update.content.type === 'text') {
            if (typeof update.content.text !== 'string') throw -32005;
            text += update.content.text;
          }
        }
      } else if (message.method && message.id !== undefined) {
        throw -32005; // No tools or permission requests.
      } else if (!message.method) {
        if (message.id !== id) throw -32005; // Only one call is outstanding, even on a parse error with id null.
        if (message.error) throw { code: message.error.code, resetsAt: message.error.data?.resetsAt };
        return message.result;
      }
    }
  }
  try {
    await call('initialize', { protocolVersion: 1, clientCapabilities: {} });
    const { sessionId } = await call('session/new', {
      cwd: process.cwd(), mcpServers: [], _meta: { krepis: { externalTools: true, systemPrompt: system } },
    });
    const result = await call('session/prompt', { sessionId, prompt: [{ type: 'text', text: prompt }] });
    if (result.stopReason !== 'end_turn') throw -32005;
    return text;
  } finally {
    child.stdin.end();
    await closed;
    for (const signal of ['SIGINT', 'SIGTERM']) process.off(signal, stop);
  }
}

async function readQuestion() {
  let question;
  try {
    question = await json(process.stdin);
  } catch {
    throw -32602;
  }
  const { system, prompt } = question ?? {};
  if (typeof system !== 'string' || typeof prompt !== 'string' || !prompt.trim()) throw -32602;
  return { system, prompt };
}

async function ask(router, question) {
  const { system, prompt } = question;
  const { mode } = await listedModel(router);
  const chat = mode === 'chat';
  const byPlan = typeof mode === 'string' && Object.hasOwn(plans, mode);
  if (!byPlan && !chat && mode !== 'responses') throw -32602;
  reportedModel = redact(model);
  if (byPlan) return askPlan(question);
  const target = new URL(router + (chat ? '/v1/chat/completions' : '/v1/responses'));
  const headers = { authorization: 'Bearer sk-' + key, 'content-type': 'application/json', ...origin };
  const body = JSON.stringify(chat
    ? { model, messages: [{ role: 'system', content: system }, { role: 'user', content: prompt }] }
    : { model, instructions: system, input: prompt });
  const answer = await patiently(() => forward(target, headers, 'POST', body));
  if (answer.statusCode !== 200) {
    answer.destroy();
    const code = codes[answer.statusCode] ?? -32005;
    throw { code, resetsAt: code === -32003 ? resetTime(answer.headers) : undefined };
  }
  const data = await json(answer);
  if (data.error != null) throw -32005;
  if (chat) {
    const choice = data.choices[0];
    if (choice.finish_reason !== 'stop') throw -32005;
    return choice.message.content;
  }
  if (data.status !== 'completed') throw -32005;
  let text = '';
  for (const item of data.output) {
    if (item.type !== 'message') continue;
    if (item.status !== undefined && item.status !== 'completed') throw -32005;
    for (const part of item.content) {
      if (part.type !== 'output_text') continue;
      if (typeof part.text !== 'string') throw -32005;
      text += part.text;
    }
  }
  return text;
}

let setup;
try {
  if (process.argv.length !== (asking ? 4 : 3) || !model) throw -32602;
  const question = asking && await readQuestion();
  // RFC 6750's token, as the router's own key list takes it. Nothing in it can end a header.
  if (!/^[\w.~+/-]+=*$/.test(key ?? '')) throw -32000;
  const url = new URL(process.env.KREPIS_ROUTER_URL);
  if (!['http:', 'https:'].includes(url.protocol) || url.username || url.password || url.search || url.hash
      || url.pathname.replace(/\/$/, '').endsWith('/v1')) throw -32000;
  const router = url.href.replace(/\/$/, '');
  if (asking) {
    const text = await ask(router, question).catch((error) => {
      throw typeof error === 'number' || error.code < 0 ? error : -32005;
    });
    if (typeof text !== 'string' || !text.trim()) throw -32005;
    process.stdout.write(redact(text));
  } else {
    const version = await discover(router);
    if (!plan.signedIn()) throw -32000;
    setup = { router, version };
  }
} catch (error) {
  const { code, resetsAt } = typeof error === 'number' ? { code: error } : error.code < 0 ? error : { code: -32000 };
  if (asking) {
    note('failed', { code, meaning: messages[code], resetsAt });
  } else {
    // A client must be able to distinguish a failed setup from a crashed transport.
    for await (const line of acpLines(process.stdin)) {
      try {
        const { id } = JSON.parse(line);
        if (id !== undefined) fail(id, code, resetsAt);
      } catch {
        fail(null, -32602);
      }
    }
  }
  process.exitCode = 1;
}
if (setup) await connect(setup.router, setup.version);
