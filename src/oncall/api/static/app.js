const byId = (id) => document.getElementById(id);
const keyInput = byId("key");
let threadId = "";
let lastQuestion = "";
let answerTrace = "";
let alerts = {};

keyInput.value = sessionStorage.getItem("apiKey") ?? "";
keyInput.addEventListener("change", () => {
  sessionStorage.setItem("apiKey", keyInput.value);
  loadIncidents();
});

async function api(path, body) {
  byId("error").textContent = "";
  const response = await fetch(path, {
    method: body ? "POST" : "GET",
    headers: { "Content-Type": "application/json", "X-API-Key": keyInput.value },
    body: body ? JSON.stringify(body) : undefined,
  });
  if (!response.ok) {
    const problem = await response.json().catch(() => ({}));
    const message = typeof problem.detail === "string" ? problem.detail : `Error ${response.status}`;
    byId("error").textContent = message;
    throw new Error(message);
  }
  return response;
}

function item(text, url) {
  const row = document.createElement("li");
  if (url && url.startsWith("https://")) {
    const link = document.createElement("a");
    link.href = url;
    link.target = "_blank";
    link.rel = "noreferrer";
    link.textContent = text;
    row.append(link);
  } else {
    row.textContent = text;
  }
  return row;
}

const handlers = {
  sources: (sources) => byId("sources").replaceChildren(...sources.map((s) => item(s.id, s.url))),
  token: (token) => byId("answer").append(token),
  done: (done) => {
    answerTrace = done.trace_id;
    byId("feedback").hidden = !answerTrace;
    if (done.invalid_citations.length) {
      byId("error").textContent = `Unverified citations: ${done.invalid_citations.join(", ")}`;
    }
  },
  error: (message) => {
    byId("error").textContent = message;
  },
};

byId("ask").addEventListener("submit", async (event) => {
  event.preventDefault();
  lastQuestion = byId("question").value;
  byId("answer").textContent = "";
  byId("sources").replaceChildren();
  byId("feedback").hidden = true;
  answerTrace = "";
  const response = await api("/query/stream", { question: lastQuestion });
  const reader = response.body.pipeThrough(new TextDecoderStream()).getReader();
  let buffer = "";
  for (let chunk = await reader.read(); !chunk.done; chunk = await reader.read()) {
    buffer += chunk.value;
    const events = buffer.split("\n\n");
    buffer = events.pop();
    for (const block of events) {
      const [name, data] = block.split("\n");
      handlers[name.slice("event: ".length)](JSON.parse(data.slice("data: ".length)));
    }
  }
});

byId("feedback").addEventListener("click", async (event) => {
  const helpful = event.target.dataset.helpful;
  if (!helpful) return;
  await api("/feedback", { trace_id: answerTrace, helpful: helpful === "true", comment: lastQuestion });
  byId("feedback").hidden = true;
});

function show(investigation) {
  threadId = investigation.thread_id;
  byId("steps").replaceChildren(...investigation.tools_used.map((tool) => item(tool)));
  const pending = investigation.pending_approval;
  byId("approval").hidden = !pending;
  if (pending) {
    byId("approvalText").textContent = `The agent wants to run ${pending.tool} with ${JSON.stringify(pending.arguments)}`;
  }
  const report = investigation.report;
  byId("report").textContent = report
    ? `Root cause: ${report.root_cause}\nService: ${report.service}\nAction: ${report.action}\n\n${report.summary}`
    : pending ? "" : `Stopped without a report: ${investigation.stop_reason}`;
}

async function loadIncidents() {
  if (!keyInput.value) return;
  const incidents = await (await api("/incidents")).json();
  alerts = Object.fromEntries(incidents.map((incident) => [incident.id, incident.alert]));
  byId("incident").replaceChildren(...incidents.map((incident) => new Option(incident.id, incident.id)));
  byId("alert").textContent = alerts[byId("incident").value] ?? "";
}

byId("incident").addEventListener("change", () => {
  byId("alert").textContent = alerts[byId("incident").value] ?? "";
});

byId("investigate").addEventListener("submit", async (event) => {
  event.preventDefault();
  byId("report").textContent = "Investigating...";
  byId("steps").replaceChildren();
  byId("approval").hidden = true;
  show(await (await api("/investigations", { incident_id: byId("incident").value })).json());
});

byId("approval").addEventListener("click", async (event) => {
  const approved = event.target.dataset.approved;
  if (!approved) return;
  byId("approval").hidden = true;
  show(await (await api(`/investigations/${encodeURIComponent(threadId)}/approval`, { approved: approved === "true" })).json());
});

loadIncidents();
